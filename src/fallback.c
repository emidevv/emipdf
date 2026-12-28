// SPDX-License-Identifier: AGPL-3.0-or-later
// Native transparency groups are painted before fallback_page is called.
// In particular, knockout handling on native pages belongs in the compositor.
#include "fallback.h"
#include "lex.h"
#include "lock.h"
#include "native_fitz.h"
#include "text.h"
#include "mark.h"
#include "image.h"
#include "samples.h"
#include "bilevel.h"
#include "comb.h"
#include "press.h"
#include "tint.h"
#include "flate.h"
#include <mupdf/pdf.h>
#include <string.h>

// The retained source is the cache key. It pins the object even if the
// Fitz store evicts its entry. Discard these references after each page.
typedef struct {
    fz_image *source, *reduced;
    int level;
} ImageCache;

static void clear_image(fz_context *ctx, ImageCache *cache)
{
    fz_drop_image(ctx, cache->reduced);
    fz_drop_image(ctx, cache->source);
    *cache = (ImageCache){0};
}

struct Fallback {
    fz_context *ctx;
    pdf_document *doc;
    fz_alloc_context allocator;
    void (*fill_text)(fz_context *, fz_device *, const fz_text *, fz_matrix m, fz_colorspace *cs, const float *color,
                      float alpha, fz_color_params params);
    void (*stroke_text)(fz_context *, fz_device *, const fz_text *, const fz_stroke_state *stroke, fz_matrix m,
                        fz_colorspace *cs, const float *color, float alpha, fz_color_params params);
    void (*clip_text)(fz_context *, fz_device *, const fz_text *, fz_matrix m, fz_rect clip);
    void (*clip_stroke_text)(fz_context *, fz_device *, const fz_text *, const fz_stroke_state *stroke, fz_matrix m,
                             fz_rect clip);
    void (*fill_image)(fz_context *, fz_device *, fz_image *, fz_matrix, float, fz_color_params);
    void (*clip_image_mask)(fz_context *, fz_device *, fz_image *, fz_matrix, fz_rect);
    ImageCache image, mask;
    Bytes file;
};

// For non-embedded CID fonts the generic substitute in MuPDF chooses
// serif vs sans from the descriptor flags alone. Many producers set
// only Nonsymbolic, even when the name identifies a standard family.
// Use the same aliases as simple PDF fonts, keeping the PDF's widths
// and character mapping. Each descriptor needs a private width table.
static fz_font *substitute(fz_context *ctx, const char *name, int bold, int italic, int exact)
{
    if (exact) return NULL;
    const char *base = pdf_clean_font_name(name);
    if (base == name) return NULL;
    bool serif = !strncmp(base, "Times-", 6);
    bool mono = !strncmp(base, "Courier", 7);
    if (!serif && !mono && strncmp(base, "Helvetica", 9)) return NULL;
    bold = bold || strstr(base, "Bold");
    italic = italic || strstr(base, "Italic") || strstr(base, "Oblique");
    int size;
    const Byte *data = pdf_lookup_substitute_font(ctx, mono, serif, bold, italic, &size);
    if (!data) return NULL;
    fz_font *face = fz_new_font_from_memory(ctx, name, data, size, 0, 1);
    fz_font_flags_t *flags = fz_font_flags(face);
    flags->is_serif = serif;
    flags->is_mono = mono;
    flags->fake_bold = bold && !flags->is_bold;
    flags->fake_italic = italic && !flags->is_italic;
    flags->is_bold = bold;
    flags->is_italic = italic;
    return face;
}

// The library's own stream over memory counts a jump in 32 bits: one of more than 2 GB ends in front of the file.
// This one lends the mapping window by window.
static int next_window(fz_context *ctx, fz_stream *s, size_t want)
{
    const Bytes *file = s->state;
    (void)ctx;
    (void)want;
    const size_t left = file->len - (size_t)s->pos;
    if (!left) return EOF;
    s->rp = (Byte *)(uintptr_t)file->data + s->pos;
    s->wp = s->rp + (left < 1u << 30 ? left : 1u << 30);
    s->pos += s->wp - s->rp;
    return *s->rp++;
}

static void seek_window(fz_context *ctx, fz_stream *s, int64_t to, int whence)
{
    const Bytes *file = s->state;
    (void)ctx;
    const int64_t len = (int64_t)file->len;
    if (whence == SEEK_END) to += len;
    else if (whence == SEEK_CUR) to += s->pos - (s->wp - s->rp);
    s->pos = to < 0 ? 0 : to > len ? len : to;
    s->rp = s->wp = NULL;
}

Fallback *fallback_open(Bytes file, int *pages)
{
    Fallback *f = calloc(1, sizeof *f);
    if (!f) return NULL;
    f->file = file;
    // It takes from the same budget as we do.
    fz_context *ctx = f->ctx = fitz_store(&f->allocator, 256u << 20);
    if (!ctx) {
        free(f);
        return NULL;
    }
    fz_install_load_system_font_funcs(ctx, substitute, NULL, NULL);
    fz_stream *s = NULL;
    fz_var(s);
    fz_var(f);
    fz_try(ctx)
    {
        s = fz_new_stream(ctx, &f->file, next_window, NULL);
        s->seek = seek_window;
        f->doc = pdf_open_document_with_stream(ctx, s);
        if (pdf_needs_password(ctx, f->doc) && !pdf_authenticate_password(ctx, f->doc, "")) {
            // A protected attachment need not protect the page. Only proceed
            // when both page data and strings use the identity filter.
            pdf_obj *enc = pdf_dict_gets(ctx, pdf_trailer(ctx, f->doc), "Encrypt");
            pdf_obj *streams = pdf_dict_gets(ctx, enc, "StmF");
            pdf_obj *strings = pdf_dict_gets(ctx, enc, "StrF");
            if (!pdf_is_name(ctx, streams) || !pdf_is_name(ctx, strings) ||
                strcmp(pdf_to_name(ctx, streams), "Identity") || strcmp(pdf_to_name(ctx, strings), "Identity"))
                fz_throw(ctx, FZ_ERROR_ARGUMENT, "protected stream or string data cannot be opened anonymously");
        }
        *pages = pdf_count_pages(ctx, f->doc);
    }
    fz_always(ctx) fz_drop_stream(ctx, s);
    fz_catch(ctx)
    {
        fz_report_error(ctx);
        fallback_close(f);
        return NULL;
    }
    return f;
}

// Nominal heights for a width-compatible TrueType substitute for
// Helvetica (Liberation Sans). Use the existing PDF width table.
static int face_kind(fz_context *ctx, fz_text_span *s)
{
    fz_font_flags_t *fl = fz_font_flags(s->font);
    if (s->wmode || !fl->ft_substitute || fl->is_serif || fl->is_mono || fl->is_italic || fl->cjk) return 0;
    const char *name = fz_font_name(ctx, s->font);
    const char *base = pdf_clean_font_name(name);
    if (!strcmp(base, "Helvetica-Bold") && strstr(name, "Arial")) return 2;
    if (base == name && !fl->is_bold && !strstr(name, "Arial")) return 1;
    return 0;
}

static fz_matrix fit_glyph(fz_context *ctx, fz_font *font, fz_text_item t, fz_matrix m, int kind)
{
    fz_rect r = fz_bound_glyph(ctx, font, t.gid, fz_identity);
    float w = fz_advance_glyph(ctx, font, t.gid, 0);
    if (kind == 1 && t.ucs >= 0x2018 && t.ucs <= 0x201d && r.y0 > .42f && r.y1 < .8f && r.y1 - r.y0 > .17f &&
        r.x1 - r.x0 > .05f && w > .12f && w < .6f) {
        float span = w * (t.ucs < 0x201c ? .44f : .78f);
        float sx = span / (r.x1 - r.x0);
        float sy = .223f / (r.y1 - r.y0);
        return fz_pre_scale(fz_pre_translate(m, .5f * (w - span) - r.x0 * sx, .465f - r.y0 * sy), sx, sy);
    }
    if (r.y1 < .4f || r.y1 > .94f || r.y0 > .1f || r.y0 < -.32f) return m;
    float y0 = r.y0;
    float y1 = r.y1;
    if (y0 < -.19f) y0 *= .208f / .218f;
    else if (y0 < -.014f && y0 > -.03f) y0 = -.01f;
    // Small letters with ascenders are taller than capitals.
    if (r.y1 < .62f) y1 = .528f + (r.y1 - (kind == 2 ? .54f : .524f)) * (kind == 2 ? 1 : .7f);
    else if (t.ucs > 0 && t.ucs <= 0x10ffff && fz_toupper(t.ucs) != t.ucs &&
             fz_encode_character(ctx, font, t.ucs) == t.gid)
        y1 *= .725f / .729f;
    else y1 *= .688f / .729f;
    float sy = (y1 - y0) / (r.y1 - r.y0);
    float sx = 1, dx = 0;
    if (kind == 2 && w >= .55f && w < .95f && r.x1 - r.x0 > .38f) {
        float left = r.x0, right = w - r.x1;
        if (left > .03f && left < .08f && right > .08f && right < .12f) {
            left = .01f;
            right = .07f;
        } else if (left >= .06f && right >= .06f) {
            left = right = .07f;
        } else if (left < .035f && right < .03f && r.y0 < 0) {
            left = right = .038f;
        }
        if (r.x0 > .05f && r.x0 < .08f && right < .04f && r.y0 < -.1f) {
            left = .067f;
            right = .041f;
        }
        sx = (w - left - right) / (r.x1 - r.x0);
        dx = left - r.x0 * sx;
    }
    // Adjust bearings relative to the PDF width. A curve on
    // either side needs less space than a long vertical stem.
    if (kind == 1 && w > .32f && w < 1.10f && r.x1 - r.x0 > .55f * w) {
        float l = r.x0 / w, right = 1 - r.x1 / w;
        bool cap = y1 > .64f && y1 < .71f;
        if (cap) {
            if (l >= .10f && l <= .14f) l = .123f;
            if (right >= .10f && right <= .14f) right = .12f;
            if (l > .045f && l < .08f) l = .07f;
            if (right > .045f && right < .08f) right = l >= .1f ? .081f : .058f;
            if (l >= 0 && l < .035f && right >= 0 && right < .035f) l = right = .005f;
        } else {
            if (l >= .09f && l < .135f) l = .119f;
            else if (l >= .045f && l < .09f) l = .077f;
            if (right >= .09f && right < .135f) right = .119f;
            else if (right >= .045f && right < .09f) right = .076f;
            else if (right > 0 && right < .045f && r.y0 < 0) right = .006f;
        }
        sx = w * (1 - l - right) / (r.x1 - r.x0);
        dx = l * w - r.x0 * sx;
    }
    return fz_pre_scale(fz_pre_translate(m, dx, y0 - r.y0 * sy), sx, sy);
}

static fz_text *fit_text(fz_context *ctx, const fz_text *text)
{
    int left = 16384;
    bool needed = false;
    for (fz_text_span *volatile s = text->head; s; s = s->next) {
        if ((unsigned)s->len > (unsigned)left) return NULL;
        left -= s->len;
        if (!needed && face_kind(ctx, s)) needed = true;
    }
    if (!needed) return NULL;

    fz_text *out = fz_new_text(ctx);
    fz_try(ctx)
    {
        for (fz_text_span *s = text->head; s; s = s->next) {
            int kind = face_kind(ctx, s);
            for (int i = 0; i < s->len; ++i) {
                fz_text_item t = s->items[i];
                fz_matrix m = s->trm;
                m.e = t.x;
                m.f = t.y;
                if (kind && t.gid > 0) m = fit_glyph(ctx, s->font, t, m, kind);
                fz_show_glyph_aux(ctx, out, s->font, m, t.adv, t.gid, t.ucs, t.cid, s->wmode, s->bidi_level,
                                  s->markup_dir, s->language);
            }
        }
    }
    fz_catch(ctx)
    {
        fz_drop_text(ctx, out);
        fz_rethrow(ctx);
    }
    return out;
}

// Adapt the horizontal stems as well as the outer bounds for
// display-size bold text. Each zone maps between corresponding
// landmarks in Nimbus Sans Bold and the TrueType substitute.
// The control points are moved with their on-curve neighbours.
typedef struct {
    fz_path *path;
    bool caps, light, open, punct;
    float x0, x1, old_stem, stem;
    bool diagonal, foot, tail;
} FitPath;

static float zone(FitPath *p, float x, float y)
{
    typedef struct {
        float src, dst;
    } Knot;
    static const Knot caps[] = {{-.023f, -.010f}, {0, 0},         {.125f, .112f}, {.331f, .295f},
                                {.456f, .415f},   {.604f, .578f}, {.729f, .688f}, {.741f, .698f}};
    static const Knot small[] = {{-.218f, -.208f}, {-.023f, -.010f}, {0, 0},         {.113f, .093f}, {.225f, .238f},
                                 {.320f, .325f},   {.427f, .435f},   {.540f, .528f}, {.549f, .538f}, {.729f, .725f}};
    const Knot *a = p->caps ? caps : small;
    int count = p->caps ? (int)(sizeof caps / sizeof *caps) : (int)(sizeof small / sizeof *small);
    static const Knot light_caps[] = {{-.023f, -.010f}, {0, 0},         {.082f, .076f}, {.333f, .319f},
                                      {.415f, .394f},   {.647f, .612f}, {.729f, .688f}, {.741f, .698f}};
    static const Knot light_small[] = {{-.218f, -.208f}, {-.023f, -.010f}, {0, 0},        {.077f, .067f},
                                       {.225f, .244f},   {.305f, .319f},   {.46f, .464f}, {.524f, .528f},
                                       {.539f, .538f},   {.729f, .725f}};
    if (p->punct) return y;
    if (p->open && x > p->x0 + .72f * (p->x1 - p->x0)) {
        float t = (p->x1 - x) / (p->x1 - p->x0);
        if (p->caps) {
            if (y > .21f && y < .29f) y -= .07f - .16f * t;
            if (y > .49f && y < .54f) y += .04f - .14f * t;
        } else {
            if (y > .13f && y < .22f) y -= .025f - .10f * t;
            if (y > .31f && y < .38f) y += .02f - .08f * t;
        }
    }
    if (p->light) {
        a = p->caps ? light_caps : light_small;
        count = p->caps ? (int)(sizeof light_caps / sizeof *light_caps)
                        : (int)(sizeof light_small / sizeof *light_small);
    }
    if (p->diagonal) {
        // Preserve the joins to the vertical stems but steepen
        // the ascending diagonal of Cyrillic I.
        float h = p->caps ? .729f : .54f;
        if (y > .025f && y < h - .025f)
            y += (x < (p->x0 + p->x1) * .5f ? -1 : 1) * h * (y < .2f * h || y > .8f * h ? .12f : .05f);
    }
    if (p->tail && x > p->x1 - .03f && y > .012f && y < .055f) y = .085f;
    if (y < a[0].src) return y + (a[0].dst - a[0].src);
    for (int i = 1; i < count; ++i)
        if (y <= a[i].src) {
            float t = (y - a[i - 1].src) / (a[i].src - a[i - 1].src);
            return a[i - 1].dst + t * (a[i].dst - a[i - 1].dst);
        }
    return y + (a[count - 1].dst - a[count - 1].src);
}

// Keep stems on opposite sides in proportion as we adjust bearings.
static float fit_x(FitPath *p, float x, float y)
{
    if (p->tail && x > p->x1 - .016f && y < .05f) return x + .04f;
    if (p->tail && x > p->x1 - .034f && y > .022f && y < .065f) return x + .012f;
    if (p->tail && x > p->x0 + .17f && x < p->x1 - .12f && y > .21f && y < .34f) return x + .012f;
    if (p->foot && x < (p->x0 + p->x1) * .5f) {
        // The left leg of El slopes down to a short curved foot.
        float t = fmaxf(0, y) / (p->caps ? .729f : .54f);
        float shift = fmaxf(0, t - .20f) * .065f;
        if (x > p->x0 + .12f) shift -= .026f;
        return x + shift;
    }
    if (!p->old_stem) return x;
    float mid = (p->x0 + p->x1) * .5f;
    float edge = x < mid ? p->x0 : p->x1;
    float pos = fabsf(x - edge);
    float d = pos < p->old_stem ? pos / p->old_stem : (1 - fminf(1, (pos - p->old_stem) / (mid - p->x0 - p->old_stem)));
    return x + (x < mid ? d : -d) * (p->stem - p->old_stem);
}

static void fit_move(fz_context *ctx, void *arg, float x, float y)
{
    FitPath *p = arg;
    fz_moveto(ctx, p->path, fit_x(p, x, y), zone(p, x, y));
}

static void fit_line(fz_context *ctx, void *arg, float x, float y)
{
    FitPath *p = arg;
    fz_lineto(ctx, p->path, fit_x(p, x, y), zone(p, x, y));
}

static void fit_curve(fz_context *ctx, void *arg, float x1, float y1, float x2, float y2, float x3, float y3)
{
    FitPath *p = arg;
    fz_curveto(ctx, p->path, fit_x(p, x1, y1), zone(p, x1, y1), fit_x(p, x2, y2), zone(p, x2, y2), fit_x(p, x3, y3),
               zone(p, x3, y3));
}

static void fit_close(fz_context *ctx, void *arg)
{
    FitPath *p = arg;
    fz_closepath(ctx, p->path);
}

static const fz_path_walker fitting = {
    .moveto = fit_move, .lineto = fit_line, .curveto = fit_curve, .closepath = fit_close};

// Keep a consistent stroke weight in a substituted sans face.
// Use the width of a representative wide lowercase character for
// condensing when available. Advances come from the PDF as before.
static float horizontal_scale(fz_context *ctx, fz_font *font, fz_font *face)
{
    int ref = fz_encode_character(ctx, face, 'm');
    if (ref > 0 && ref == fz_encode_character(ctx, font, 'm') && ref < font->width_count && font->width_table) {
        float native = fz_advance_glyph(ctx, face, ref, 0);
        float w = .001f * font->width_table[ref];
        if (w > .3f && w < native * .9f) return w / native;
    }
    return 1;
}

static void fill_letter(fz_context *ctx, fz_device *dev, fz_text_span *s, fz_text_item t, int kind, fz_matrix m,
                        fz_font *face, float scale, fz_colorspace *cs, const float *color, fz_color_params params)
{
    fz_path *path = fz_outline_glyph(ctx, s->font, t.gid, fz_identity);
    if (!path) return;
    fz_path *fitted = NULL;
    fz_var(fitted);
    fz_try(ctx)
    {
        fz_rect r = fz_bound_glyph(ctx, s->font, t.gid, fz_identity);
        bool lower = t.ucs > 0 && t.ucs <= 0x10ffff && fz_toupper(t.ucs) != t.ucs &&
                     fz_encode_character(ctx, s->font, t.ucs) == t.gid;
        fitted = fz_new_path(ctx);
        FitPath p = {.path = fitted, .caps = r.y1 > .62f && !lower, .x0 = r.x0, .x1 = r.x1};
        p.light = kind == 1;
        p.punct = r.y1 < .4f || r.y0 > .1f || r.y1 > .94f || r.y0 < -.32f;
        p.open = p.light && (t.ucs == 'C' || t.ucs == 'c' || t.ucs == 0x421 || t.ucs == 0x441);
        fz_matrix width = fit_glyph(ctx, s->font, t, fz_identity, kind);
        float w = fz_advance_glyph(ctx, s->font, t.gid, 0);
        if (!p.light && r.x1 - r.x0 > .38f && width.a > .8f && width.a < 1.2f) {
            if (p.caps) {
                p.old_stem = .15f;
                p.stem = .145f / width.a;
            } else if (r.y0 == 0 && r.y1 > .5f) {
                p.old_stem = w > .7f ? .133f : .14f;
                p.stem = (w > .7f ? .12f : .132f) / width.a;
            }
        }
        if (kind == 2 && t.ucs > 0 && t.ucs <= 0x10ffff && fz_encode_character(ctx, s->font, t.ucs) == t.gid) {
            int c = fz_toupper(t.ucs);
            p.foot = c == 0x41b;
            p.diagonal = c == 0x418 || c == 0x419;
            p.tail = t.ucs == 'a' || t.ucs == 0x430;
            if (p.diagonal && p.old_stem > 0) p.stem = p.caps ? .134f : .127f;
            if (p.foot && p.old_stem > 0) p.stem = (p.caps ? .145f : .137f) / width.a;
        }
        fz_walk_path(ctx, path, &fitting, &p);
        if (!p.punct) {
            width.d = 1;
            width.f = 0;
        }
        fz_matrix pen = s->trm;
        pen.e = t.x;
        pen.f = t.y;
        pen = fz_concat(pen, m);

        if (kind == 1 && t.gid < face->glyph_count && w > .1f) {
            float natural = fz_advance_glyph(ctx, face, t.gid, 0) * scale;
            if (w > .7f * natural && w < 1.6f * natural) pen = fz_pre_scale(pen, natural / w, 1);
        }
        pen = fz_concat(width, pen);
        fz_fill_path(ctx, dev, fitted, 0, pen, cs, color, 1, params);
    }
    fz_always(ctx)
    {
        fz_drop_path(ctx, fitted);
        fz_drop_path(ctx, path);
    }
    fz_catch(ctx) fz_rethrow(ctx);
}

static bool large_text(fz_context *ctx, fz_device *dev, const fz_text *text, fz_matrix m, fz_colorspace *cs,
                       const float *color, fz_color_params params)
{
    int left = 512;
    bool sans = false;
    for (fz_text_span *volatile s = text->head; s; s = s->next) {
        if (!face_kind(ctx, s) || (unsigned)s->len > (unsigned)left) return false;
        left -= s->len;
        sans |= face_kind(ctx, s) == 1;
        fz_matrix pen = fz_concat(s->trm, m);
        float size = fz_matrix_expansion(pen);
        if (!(size >= 32 && size <= 512) || !(fz_matrix_max_expansion(pen) <= 768)) return false;
    }
    fz_font *face = sans ? fz_new_base14_font(ctx, "Helvetica") : NULL;
    fz_try(ctx)
    {
        for (fz_text_span *s = text->head; s; s = s->next) {
            int kind = face_kind(ctx, s);
            float scale = kind == 1 ? horizontal_scale(ctx, s->font, face) : 1;
            for (int i = 0; i < s->len; ++i) {
                fz_text_item t = s->items[i];
                if (t.gid < 0) continue;
                fill_letter(ctx, dev, s, t, kind, m, face, scale, cs, color, params);
            }
        }
    }
    fz_always(ctx) fz_drop_font(ctx, face);
    fz_catch(ctx) fz_rethrow(ctx);
    return true;
}

static void fill_text(fz_context *ctx, fz_device *dev, const fz_text *text, fz_matrix m, fz_colorspace *cs,
                      const float *color, float alpha, fz_color_params params)
{
    Fallback *f = fz_user_context(ctx);
    if (alpha == 1 && large_text(ctx, dev, text, m, cs, color, params)) return;
    fz_text *fit = fit_text(ctx, text);
    fz_try(ctx) f->fill_text(ctx, dev, fit ? fit : text, m, cs, color, alpha, params);
    fz_always(ctx) fz_drop_text(ctx, fit);
    fz_catch(ctx) fz_rethrow(ctx);
}

static void stroke_text(fz_context *ctx, fz_device *dev, const fz_text *text, const fz_stroke_state *stroke,
                        fz_matrix m, fz_colorspace *cs, const float *color, float alpha, fz_color_params params)
{
    Fallback *f = fz_user_context(ctx);
    fz_text *fit = fit_text(ctx, text);
    fz_try(ctx) f->stroke_text(ctx, dev, fit ? fit : text, stroke, m, cs, color, alpha, params);
    fz_always(ctx) fz_drop_text(ctx, fit);
    fz_catch(ctx) fz_rethrow(ctx);
}

static void clip_text(fz_context *ctx, fz_device *dev, const fz_text *text, fz_matrix m, fz_rect clip)
{
    Fallback *f = fz_user_context(ctx);
    fz_text *fit = fit_text(ctx, text);
    fz_try(ctx) f->clip_text(ctx, dev, fit ? fit : text, m, clip);
    fz_always(ctx) fz_drop_text(ctx, fit);
    fz_catch(ctx) fz_rethrow(ctx);
}

static void clip_stroke_text(fz_context *ctx, fz_device *dev, const fz_text *text, const fz_stroke_state *stroke,
                             fz_matrix m, fz_rect clip)
{
    Fallback *f = fz_user_context(ctx);
    fz_text *fit = fit_text(ctx, text);
    fz_try(ctx) f->clip_stroke_text(ctx, dev, fit ? fit : text, stroke, m, clip);
    fz_always(ctx) fz_drop_text(ctx, fit);
    fz_catch(ctx) fz_rethrow(ctx);
}

// A Form XObject is clipped to its BBox. If that clip has no area, no
// instruction inside can contribute to the page. Running such forms can
// still leak an unfinished path or pending W/W* into the caller in MuPDF.
// Substitute an empty form at the invocation site, preserving the original
// stream for other uses (including page contents and annotation streams).
static bool zero_area(fz_context *ctx, pdf_obj *form)
{
    pdf_obj *box = pdf_dict_get(ctx, form, PDF_NAME(BBox));
    if (pdf_array_len(ctx, box) != 4) return false;
    for (int i = 0; i < 4; ++i)
        if (!pdf_is_number(ctx, pdf_array_get(ctx, box, i))) return false;
    fz_rect r = pdf_to_rect(ctx, box);
    return r.x0 == r.x1 || r.y0 == r.y1;
}

typedef struct {
    int entries;
    size_t bytes;
    Byte *scratch;
    pdf_obj *empty;
} FormWalk;

// Paths, unlike the graphics state, are unaffected by q and Q. In a
// malformed form, a path or a pending clip can thus outlive the implicit
// restore at the end of Do. Track path construction and termination, never
// interpreting keywords in strings, dictionaries or inline image data.
static bool unfinished_path(Bytes code)
{
    Lexer s = lexer(code);
    bool pending = false;
    while (s.p < s.end) {
        Obj v = object(&s);
        if (v.kind == END) break;
        if (v.kind == INVALID || v.kind > KEYWORD || word(v, "BI")) return false;
        if (v.kind != KEYWORD) continue;
        if (word(v, "m") || word(v, "re") || word(v, "W") || word(v, "W*")) pending = true;
        else if (pending && (word(v, "n") || word(v, "f") || word(v, "F") || word(v, "f*") || word(v, "S") ||
                             word(v, "s") || word(v, "B") || word(v, "B*") || word(v, "b") || word(v, "b*")))
            pending = false;
    }
    return pending;
}

// The walk visits named resources, including ones the page may never
// invoke. Only open bounded, ordinary content filters in this pass.
static bool simple_stream(fz_context *ctx, pdf_obj *form)
{
    if (!pdf_is_stream(ctx, form) || pdf_dict_get(ctx, form, PDF_NAME(F))) return false;
    pdf_obj *filters = pdf_dict_get(ctx, form, PDF_NAME(Filter));
    if (!filters) return true;
    bool array = pdf_is_array(ctx, filters);
    int n = array ? pdf_array_len(ctx, filters) : 1;
    if (n > 4) return false;
    for (int i = 0; i < n; ++i) {
        pdf_obj *f = array ? pdf_array_get(ctx, filters, i) : filters;
        if (!pdf_name_eq(ctx, f, PDF_NAME(FlateDecode)) && !pdf_name_eq(ctx, f, PDF_NAME(Fl)) &&
            !pdf_name_eq(ctx, f, PDF_NAME(ASCII85Decode)) && !pdf_name_eq(ctx, f, PDF_NAME(A85)) &&
            !pdf_name_eq(ctx, f, PDF_NAME(ASCIIHexDecode)) && !pdf_name_eq(ctx, f, PDF_NAME(AHx)) &&
            !pdf_name_eq(ctx, f, PDF_NAME(RunLengthDecode)) && !pdf_name_eq(ctx, f, PDF_NAME(RL)) &&
            !pdf_name_eq(ctx, f, PDF_NAME(LZWDecode)) && !pdf_name_eq(ctx, f, PDF_NAME(LZW)))
            return false;
    }
    return true;
}

// Finish an abandoned path without painting it. Change only the Form
// reference, so any other user of the source stream keeps its bytes.
static void finish_form(fz_context *ctx, pdf_document *doc, FormWalk *walk, pdf_obj *dict, int i, pdf_obj *form)
{
    enum { LIMIT = 256 << 10 };
    if (!walk->bytes || !simple_stream(ctx, form)) return;
    int64_t encoded = pdf_dict_get_int64(ctx, form, PDF_NAME(Length));
    if (encoded < 0 || (uint64_t)encoded >= walk->bytes) return;
    walk->bytes -= (size_t)encoded;
    fz_stream *in = NULL;
    fz_buffer *buf = NULL;
    pdf_obj *copy = NULL;
    fz_var(in);
    fz_var(buf);
    fz_var(copy);
    fz_try(ctx)
    {
        if (!walk->scratch) walk->scratch = fz_malloc(ctx, LIMIT);
        size_t limit = walk->bytes < LIMIT ? walk->bytes : LIMIT;
        in = pdf_open_stream(ctx, form);
        size_t n = fz_read(ctx, in, walk->scratch, limit);
        walk->bytes -= n;
        if (n < limit && !in->error && unfinished_path((Bytes){walk->scratch, n})) {
            copy = pdf_copy_dict(ctx, form);
            buf = fz_new_buffer_from_copied_data(ctx, walk->scratch, n);
            fz_append_string(ctx, buf, "\nn\n");
            pdf_obj *key = pdf_dict_get_key(ctx, dict, i);
            pdf_dict_put_drop(ctx, dict, key, pdf_add_stream(ctx, doc, buf, copy, 0));
        }
    }
    fz_always(ctx)
    {
        pdf_drop_obj(ctx, copy);
        fz_drop_buffer(ctx, buf);
        fz_drop_stream(ctx, in);
    }
    fz_catch(ctx) fz_report_error(ctx);
}

static void check_forms(fz_context *ctx, pdf_document *doc, pdf_obj *resources, int depth, FormWalk *walk,
                        pdf_cycle_list *up)
{
    pdf_obj *dict = pdf_dict_get(ctx, resources, PDF_NAME(XObject));
    int n = pdf_dict_len(ctx, dict);
    for (int i = 0; i < n && walk->entries > 0; ++i) {
        --walk->entries;
        pdf_obj *form = pdf_dict_get_val(ctx, dict, i);
        pdf_cycle_list here;
        if (!pdf_name_eq(ctx, pdf_dict_get(ctx, form, PDF_NAME(Subtype)), PDF_NAME(Form)) ||
            pdf_cycle(ctx, &here, up, form))
            continue;
        if (zero_area(ctx, form)) {
            if (!walk->empty) {
                fz_buffer *buf = fz_new_buffer(ctx, 1);
                fz_try(ctx) walk->empty = pdf_new_xobject(ctx, doc, fz_unit_rect, fz_identity, NULL, buf);
                fz_always(ctx) fz_drop_buffer(ctx, buf);
                fz_catch(ctx) fz_rethrow(ctx);
            }
            pdf_dict_put(ctx, dict, pdf_dict_get_key(ctx, dict, i), walk->empty);
        } else {
            if (depth < 32) check_forms(ctx, doc, pdf_xobject_resources(ctx, form), depth + 1, walk, &here);
            finish_form(ctx, doc, walk, dict, i, form);
        }
    }
}

static bool is_box(fz_context *ctx, pdf_obj *v, fz_rect *box)
{
    if (!pdf_is_array(ctx, v) || pdf_array_len(ctx, v) != 4) return false;
    for (int i = 0; i < 4; ++i)
        if (!pdf_is_number(ctx, pdf_array_get(ctx, v, i))) return false;
    fz_rect r = pdf_to_rect(ctx, v);
    if (fz_is_empty_rect(r)) return false;
    *box = r;
    return true;
}

// The frame of a page as file_page() sees it. Of a page that is no dictionary
// the library makes an empty one.
static void repair_frame(fz_context *ctx, pdf_obj *page)
{
    if (!pdf_is_dict(ctx, page)) return;
    fz_try(ctx)
    {
        fz_rect media = {0, 0, 612, 792}, crop = {0};
        pdf_obj *v = pdf_dict_get_inheritable(ctx, page, PDF_NAME(CropBox));
        if (!is_box(ctx, pdf_dict_get_inheritable(ctx, page, PDF_NAME(MediaBox)), &media))
            pdf_dict_put_rect(ctx, page, PDF_NAME(MediaBox), media);
        if (v && (!is_box(ctx, v, &crop) || fz_is_empty_rect(fz_intersect_rect(crop, media))))
            pdf_dict_put_rect(ctx, page, PDF_NAME(CropBox), media);
        v = pdf_dict_get_inheritable(ctx, page, PDF_NAME(Rotate));
        if (v && (!pdf_is_number(ctx, v) || fmod(pdf_to_real(ctx, v), 90)))
            pdf_dict_put_int(ctx, page, PDF_NAME(Rotate), 0);
        v = pdf_dict_get(ctx, page, PDF_NAME(UserUnit));
        if (v && !(pdf_to_real(ctx, v) > 0)) pdf_dict_put_int(ctx, page, PDF_NAME(UserUnit), 1);
    }
    fz_catch(ctx) fz_report_error(ctx);
}

static void repair_forms(fz_context *ctx, pdf_page *page)
{
    FormWalk walk = {.entries = 4096, .bytes = 4u << 20};
    fz_var(walk);
    fz_try(ctx) check_forms(ctx, page->doc, pdf_page_resources(ctx, page), 0, &walk, NULL);
    fz_always(ctx)
    {
        pdf_drop_obj(ctx, walk.empty);
        fz_free(ctx, walk.scratch);
    }
    fz_catch(ctx) fz_report_error(ctx);
}

#ifndef EMIPDF_NO_FONT_RUNS

// Repeated selections of the same missing font can cause an exception
// per Tf in the substitute font loader. No paint, save, restore or other
// operator can observe an identical selection followed immediately by
// another. Blanking the earlier instruction preserves token boundaries.
// Parse compound operands as a unit and never scan inline image bytes.
static bool coalesce(Byte *data, size_t size)
{
    Lexer s = lexer((Bytes){data, size});
    Obj font = {0}, point = {0}, previous = {0}, prior_size = {0};
    const Byte *end = NULL;
    int args = 0;
    bool changed = false;
    while (s.p < s.end) {
        Lexer before = s;
        Obj v = token(&s);
        if (v.kind == END) break;
        if (v.kind == DICT || v.kind == ARRAY) {
            s = before;
            v = object(&s);
            if (v.kind != DICT && v.kind != ARRAY) return false;
        }
        if (v.kind != KEYWORD) {
            if (v.kind == INVALID || v.kind == RDICT || v.kind == RBRACKET || v.kind == PROC || v.kind == RPROC)
                return false;
            if (!args) font = v;
            if (args == 1) point = v;
            ++args;
            continue;
        }
        if (word(v, "BI")) return false;
        if (word(v, "Tf") && args == 2 && font.kind == NAME && point.kind == NUMBER) {
            if (end && same_name(font, previous) && point.raw.len == prior_size.raw.len &&
                !memcmp(point.raw.data, prior_size.raw.data, point.raw.len)) {
                memset(data + (previous.raw.data - data), ' ', (size_t)(end - previous.raw.data));
                changed = true;
            }
            previous = font;
            prior_size = point;
            end = s.p;
        } else end = NULL;
        args = 0;
    }
    return changed;
}

static void compact_fonts(fz_context *ctx, pdf_page *page)
{
    pdf_obj *obj = pdf_page_contents(ctx, page);
    if (!pdf_is_stream(ctx, obj) || !pdf_dict_gets(ctx, pdf_page_resources(ctx, page), "Font")) return;
    fz_buffer *buf = NULL;
    fz_stream *in = NULL;
    fz_var(buf);
    fz_var(in);
    fz_try(ctx)
    {
        in = pdf_open_stream(ctx, obj);
        Byte block[16384];
        size_t used = fz_read(ctx, in, block, sizeof block);
        // Only pay for an extra parse if the first input block is dense
        // in font selections. This is a cost test, never a proof.
        size_t count = 0;
        for (size_t j = 1; j < used; ++j) count += block[j - 1] == 'T' && block[j] == 'f';
        if (count >= 64) {
            buf = fz_new_buffer(ctx, used);
            size_t total = 0;
            do {
                fz_append_data(ctx, buf, block, used);
                total += used;
            } while (total < (64u << 20) && (used = fz_read(ctx, in, block, sizeof block)));
            Byte *data;
            if (!used && !in->error && fz_buffer_storage(ctx, buf, &data) == total && coalesce(data, total)) {
                // A new stream is private to this in-memory page. Other
                // users of the source object retain its original bytes.
                pdf_obj *ref = pdf_add_stream(ctx, page->doc, buf, NULL, 0);
                pdf_dict_puts_drop(ctx, page->obj, "Contents", ref);
            }
        }
    }
    fz_always(ctx)
    {
        fz_drop_stream(ctx, in);
        fz_drop_buffer(ctx, buf);
    }
    fz_catch(ctx) fz_report_error(ctx);
}
#endif

// For a deeply downscaled JPEG 2000 image use its wavelet pyramid.
// MuPDF's public image loader always decodes JPX at full resolution,
// even when Fitz will immediately discard most of the samples. Use
// the OpenJPEG decoder already bundled in libmupdf-third. The public
// OpenJPEG 2.x declarations below have MuPDF's symbol prefix (the
// separate openjpeg.h isn't installed with the MuPDF headers).
/*
* The copyright in this software is being made available under the 2-clauses
* BSD License, included below. This software may be subject to other third
* party and contributor rights, including patent rights, and no such rights
* are granted under this license.
*
* Copyright (c) 2002-2014, Universite catholique de Louvain (UCL), Belgium
* Copyright (c) 2002-2014, Professor Benoit Macq
* Copyright (c) 2001-2003, David Janssens
* Copyright (c) 2002-2003, Yannick Verschueren
* Copyright (c) 2003-2007, Francois-Olivier Devaux
* Copyright (c) 2003-2014, Antonin Descampe
* Copyright (c) 2005, Herve Drolon, FreeImage Team
* Copyright (c) 2006-2007, Parvatha Elangovan
* Copyright (c) 2008, Jerome Fimes, Communications & Systemes <jerome.fimes@c-s.fr>
* Copyright (c) 2010-2011, Kaori Hagihara
* Copyright (c) 2011-2012, Centre National d'Etudes Spatiales (CNES), France
* Copyright (c) 2012, CS Systemes d'Information, France
* All rights reserved.
*
* Redistribution and use in source and binary forms, with or without
* modification, are permitted provided that the following conditions
* are met:
* 1. Redistributions of source code must retain the above copyright
*    notice, this list of conditions and the following disclaimer.
* 2. Redistributions in binary form must reproduce the above copyright
*    notice, this list of conditions and the following disclaimer in the
*    documentation and/or other materials provided with the distribution.
*
* THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS `AS IS'
* AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
* IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
* ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
* LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
* CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
* SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
* INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
* CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
* ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
* POSSIBILITY OF SUCH DAMAGE.
*/
enum COLOR_SPACE {
    OPJ_CLRSPC_UNKNOWN = -1,
    OPJ_CLRSPC_UNSPECIFIED,
    OPJ_CLRSPC_SRGB,
    OPJ_CLRSPC_GRAY,
    OPJ_CLRSPC_SYCC,
    OPJ_CLRSPC_EYCC,
    OPJ_CLRSPC_CMYK
};
enum CODEC_FORMAT { OPJ_CODEC_UNKNOWN = -1, OPJ_CODEC_J2K, OPJ_CODEC_JPT, OPJ_CODEC_JP2, OPJ_CODEC_JPP, OPJ_CODEC_JPX };
struct opj_dparameters {
    uint32_t cp_reduce, cp_layer;
    char infile[4096], outfile[4096];
    int decod_format, cod_format;
    uint32_t DA_x0, DA_x1, DA_y0, DA_y1;
    int m_verbose;
    uint32_t tile_index, nb_tile_to_decode;
    int jpwl_correct, jpwl_exp_comps, jpwl_max_tiles;
    unsigned flags;
};
struct opj_image_comp {
    uint32_t dx, dy, w, h, x0, y0, prec, bpp, sgnd, resno_decoded, factor;
    int32_t *data;
    uint16_t alpha;
};
struct opj_image {
    uint32_t x0, y0, x1, y1, numcomps;
    enum COLOR_SPACE color_space;
    struct opj_image_comp *comps;
    Byte *icc_profile_buf;
    uint32_t icc_profile_len;
};
typedef void *opj_codec_t;
typedef void *opj_stream_t;

// Some shared builds export only Fitz itself. Let the usual Fitz
// image path handle JPX when the bundled codec API isn't exported.
#if defined(__APPLE__) && defined(__clang__)
#define OPJ_OPTIONAL __attribute__((weak_import))
#elif defined(__GNUC__)
#define OPJ_OPTIONAL __attribute__((weak))
#else
#define OPJ_OPTIONAL
#endif
extern OPJ_OPTIONAL opj_codec_t *fz_opj_create_decompress(enum CODEC_FORMAT);
extern OPJ_OPTIONAL void fz_opj_destroy_codec(opj_codec_t *);
extern OPJ_OPTIONAL void fz_opj_set_default_decoder_parameters(struct opj_dparameters *);
extern OPJ_OPTIONAL int fz_opj_setup_decoder(opj_codec_t *, struct opj_dparameters *);
extern OPJ_OPTIONAL opj_stream_t *fz_opj_stream_default_create(int);
extern OPJ_OPTIONAL void fz_opj_stream_destroy(opj_stream_t *);
extern OPJ_OPTIONAL void fz_opj_stream_set_user_data(opj_stream_t *, void *, void (*)(void *));
extern OPJ_OPTIONAL void fz_opj_stream_set_user_data_length(opj_stream_t *, uint64_t);
extern OPJ_OPTIONAL void fz_opj_stream_set_read_function(opj_stream_t *, size_t (*)(void *, size_t, void *));
extern OPJ_OPTIONAL void fz_opj_stream_set_skip_function(opj_stream_t *, int64_t (*)(int64_t, void *));
extern OPJ_OPTIONAL void fz_opj_stream_set_seek_function(opj_stream_t *, int (*)(int64_t, void *));
extern OPJ_OPTIONAL int fz_opj_read_header(opj_stream_t *, opj_codec_t *, struct opj_image **);
extern OPJ_OPTIONAL int fz_opj_decode(opj_codec_t *, opj_stream_t *, struct opj_image *);
extern OPJ_OPTIONAL void fz_opj_image_destroy(struct opj_image *);
#undef OPJ_OPTIONAL

static bool has_jpx_decoder(void)
{
#if defined(__GNUC__)
    return fz_opj_create_decompress && fz_opj_destroy_codec && fz_opj_set_default_decoder_parameters &&
           fz_opj_setup_decoder && fz_opj_stream_default_create && fz_opj_stream_destroy &&
           fz_opj_stream_set_user_data && fz_opj_stream_set_user_data_length && fz_opj_stream_set_read_function &&
           fz_opj_stream_set_skip_function && fz_opj_stream_set_seek_function && fz_opj_read_header && fz_opj_decode &&
           fz_opj_image_destroy;
#else
    return true;
#endif
}

typedef struct {
    const Byte *src;
    size_t size, pos;
} JpxInput;

static size_t jpx_read(void *out, size_t count, void *arg)
{
    JpxInput *s = arg;
    size_t left = s->size - s->pos;
    if (!left) return SIZE_MAX;
    if (count > left) count = left;
    memcpy(out, s->src + s->pos, count);
    s->pos += count;
    return count;
}

static int64_t jpx_skip(int64_t delta, void *arg)
{
    JpxInput *s = arg;
    if (delta < 0 || (uint64_t)delta > s->size - s->pos) return -1;
    s->pos += (size_t)delta;
    return delta;
}

static int jpx_seek(int64_t pos, void *arg)
{
    JpxInput *s = arg;
    if (pos < 0 || (uint64_t)pos > s->size) return 0;
    s->pos = (size_t)pos;
    return 1;
}

// No throwing calls in the codec callbacks. The Fitz lock routes all
// OpenJPEG allocations through this document's checked allocator.
// Without a width any size will do. A caller with an indexed colour space
// wants the values themselves, not the palette of the file.
static struct opj_image *read_level(JpxInput *input, int level, unsigned w, unsigned h, bool indexed)
{
    enum CODEC_FORMAT format = input->src[0] == 255 && input->src[1] == 79 ? OPJ_CODEC_J2K : OPJ_CODEC_JP2;
    opj_codec_t *codec = fz_opj_create_decompress(format);
    if (!codec) return NULL;
    opj_stream_t *stream = fz_opj_stream_default_create(1);
    struct opj_image *img = NULL;
    if (stream) {
        struct opj_dparameters params;
        fz_opj_set_default_decoder_parameters(&params);
        params.cp_reduce = level;
        params.flags |= indexed;  // OPJ_DPARAMETERS_IGNORE_PCLR_CMAP_CDEF_FLAG
        fz_opj_stream_set_user_data(stream, input, NULL);
        fz_opj_stream_set_user_data_length(stream, input->size);
        fz_opj_stream_set_read_function(stream, jpx_read);
        fz_opj_stream_set_skip_function(stream, jpx_skip);
        fz_opj_stream_set_seek_function(stream, jpx_seek);
        if (!fz_opj_setup_decoder(codec, &params) || !fz_opj_read_header(stream, codec, &img) || !img || img->x0 ||
            img->y0 || (w && (img->x1 != w || img->y1 != h)) || img->numcomps > 32 ||
            !fz_opj_decode(codec, stream, img)) {
            if (img) fz_opj_image_destroy(img);
            img = NULL;
        }
        fz_opj_stream_destroy(stream);
    }
    fz_opj_destroy_codec(codec);
    return img;
}

static fz_pixmap *jpx_pixels(fz_context *ctx, fz_image *source, struct opj_image *img, int level)
{
    unsigned n = source->n, channels = img->numcomps;
    if (!img->comps || channels < n || channels > n + 1 ||
        (img->color_space != OPJ_CLRSPC_UNSPECIFIED &&
         img->color_space != (n == 3 ? OPJ_CLRSPC_SRGB : OPJ_CLRSPC_GRAY)))
        return NULL;
    unsigned step = 1u << level;
    unsigned w = ((unsigned)source->w + step - 1) / step;
    unsigned h = ((unsigned)source->h + step - 1) / step;
    for (unsigned i = 0; i < channels; ++i) {
        struct opj_image_comp *c = &img->comps[i];
        if (!c->data || c->dx != 1 || c->dy != 1 || c->x0 || c->y0 || c->w != w || c->h != h || c->prec != 8 ||
            c->sgnd || c->factor != (unsigned)level || (i < n ? c->alpha != 0 : c->alpha != 1))
            return NULL;
    }
    // Wavelets filter straight color components and alpha separately.
    // These are poor estimates of premultiplied samples near transparency
    // edges. Leave such images to the full decoder.
    if (channels > n) {
        const int32_t *a = img->comps[n].data;
        for (size_t i = 0; i < (size_t)w * h; ++i)
            if (a[i] != 255) return NULL;
    }
    fz_pixmap *pix = fz_new_pixmap(ctx, source->colorspace, w, h, NULL, 0);
    for (unsigned i = 0; i < n; ++i) {
        const int32_t *plane = img->comps[i].data;
        for (unsigned y = 0; y < h; ++y) {
            Byte *row = pix->samples + y * pix->stride;
            for (unsigned x = 0; x < w; ++x) row[n * x + i] = (Byte)*plane++;
        }
    }
    return pix;
}

static fz_image *reduce_jpx(fz_context *ctx, fz_image *source, fz_buffer *buf, int level)
{
    Byte *data;
    size_t size = fz_buffer_storage(ctx, buf, &data);
    if (size < 2 || size > (256u << 20)) return NULL;
    JpxInput input = {data, size, 0};
    struct opj_image *img = NULL;
    fz_pixmap *pix = NULL;
    fz_image *reduced = NULL;
    fz_var(img);
    fz_var(pix);
    fz_var(reduced);
    fz_try(ctx)
    {
        fz_opj_lock(ctx);
        img = read_level(&input, level, (unsigned)source->w, (unsigned)source->h, false);
        if (img) pix = jpx_pixels(ctx, source, img, level);
        if (pix) reduced = fz_new_image_from_pixmap(ctx, pix, NULL);
    }
    fz_always(ctx)
    {
        if (img) fz_opj_image_destroy(img);
        fz_opj_unlock(ctx);
        fz_drop_pixmap(ctx, pix);
    }
    fz_catch(ctx) fz_report_error(ctx);
    return reduced;
}

// ---- Pictures that the streaming painters leave ------------------------
//
// image.c and samples.c draw upright gray, RGB and stencil pictures straight
// from their samples. Here are the others: JPEG 2000 and JBIG2, chains of
// filters, 16 bits, every colour space, masks with a grid of their own, and
// pictures that are turned, skewed or clipped by a path. The codecs belong to
// MuPDF and only get compressed bytes. Sizes, parameters, colours and masks
// are read here, and what is not understood is refused, not guessed.

// The dictionary of a picture and its bytes. An inline one has short names.
typedef struct {
    File *file;
    Obj dict;
    Bytes raw;
    bool brief;
} Source;

typedef struct {
    int w, h, n, bits;     // the samples as they were decoded
    double wide, high;     // the whole picture, measured in them
    size_t stride, taken;  // taken: bytes of the source that the samples need
    const Byte *data;
    Buffer hold;
    Jpx *jpx;    // the samples are still in there
    bool later;  // and may be so
    Arena arena;
    Tint tint;
    bool stencil, keyed, ready;  // ready: the samples are RGB already
    bool smooth;                 // no jumps between the colours of near samples
    bool empty;                  // no codec can make a picture of it
    double shift;                // its samples lie that much more to the left and to the top
    double decode[2 * MAX_PARTS];
    int key[2 * MAX_PARTS];
    Byte (*table)[4];  // premultiplied RGBA for each value of a single component
    float (*cube)[3];  // colours of three components, 33 steps in each
    Press *press;      // for the samples of four inks
} Plane;

enum { NO_CODEC, JPEG_CODEC, FAX_CODEC, BILEVEL_CODEC, WAVELET_CODEC };
typedef struct {
    int kind, transform, level;
    int k, eol, align, cols, rows, end, black;
} Codec;
enum { MAX_PICTURE = 512u << 20, CUBE = 33 };

static inline double limited(double v, double lo, double hi) { return v > lo ? v < hi ? v : hi : lo; }

static const Byte *find(const Byte *p, const Byte *end, const char *word)
{
    size_t n = strlen(word);
    while ((size_t)(end - p) >= n && (p = memchr(p, word[0], (size_t)(end - p) - n + 1))) {
        if (!memcmp(p, word, n)) return p;
        ++p;
    }
    return NULL;
}

static Obj entry(const Source *s, const char *key, const char *brief)
{
    Obj v = get(s->file, s->dict, key);
    if (!v.kind && s->brief) v = get(s->file, s->dict, brief);
    return word(v, "null") ? (Obj){0} : v;
}

static bool flag(File *file, Obj dict, const char *key, int fallback, int *out)
{
    Obj v = get(file, dict, key);
    *out = v.kind ? word(v, "true") : fallback;
    return !v.kind || *out || word(v, "false");
}

static bool whole(File *file, Obj dict, const char *key, int fallback, int *out)
{
    Obj v = get(file, dict, key);
    bool good = v.kind == NUMBER && v.integer && fabs(v.num) <= 1000000;
    *out = good ? (int)v.num : fallback;
    return !v.kind || good;
}

// Exactly count bytes, or nothing. What the codec has beyond them is ignored.
static bool run_codec(const Codec *c, Bytes in, Byte *out, size_t count)
{
    fz_alloc_context allocator;
    fz_context *ctx = native_fitz(&allocator);
    if (!ctx) return false;
    fz_stream *source = NULL, *stream = NULL;
    bool ok = false;
    fz_var(source);
    fz_var(stream);
    fz_var(ok);
    fz_try(ctx)
    {
        source = fz_open_memory(ctx, in.data, in.len);
        if (c->kind == JPEG_CODEC) stream = fz_open_dctd(ctx, source, c->transform, 0, c->level, NULL);
        else stream = fz_open_faxd(ctx, source, c->k, c->eol, c->align, c->cols, c->rows, c->end, c->black);
        ok = fz_read(ctx, stream, out, count) == count && !stream->error && !source->error;
    }
    fz_always(ctx)
    {
        fz_drop_stream(ctx, stream);
        fz_drop_stream(ctx, source);
    }
    fz_catch(ctx)
    {
        fz_report_error(ctx);
        ok = false;
    }
    fz_drop_context(ctx);
    return ok;
}

// The frame of a JPEG picture: 8 bits, sequential or progressive.
static bool jpeg_size(Bytes raw, int *w, int *h, int *n)
{
    const Byte *p = raw.data;
    if (raw.len < 4 || p[0] != 255 || p[1] != 216) return false;
    for (size_t i = 2; i < raw.len;) {
        if (p[i] != 255) return false;
        while (i < raw.len && p[i] == 255) ++i;
        if (raw.len - i < 9) return false;
        unsigned marker = p[i++], size = 256u * p[i] + p[i + 1];
        if (size < 2 || size > raw.len - i) return false;
        if (marker >= 0xc0 && marker <= 0xc2) {
            *h = 256 * p[i + 3] + p[i + 4];
            *w = 256 * p[i + 5] + p[i + 6];
            *n = p[i + 7];
            return p[i + 2] == 8 && size == (unsigned)(8 + 3 * *n) && *w && *h && (*n == 1 || *n == 3 || *n == 4);
        }
        if (marker == 0xda || marker == 0xd9 || (marker >= 0xc3 && marker <= 0xcf && marker != 0xc4 && marker != 0xcc))
            return false;
        i += size;
    }
    return false;
}

static void from_ycc(Byte *c, size_t size)
{
    for (const Byte *end = c + size; c < end; c += 3) {
        double y = c[0] / 255., b = c[1] / 255. - .5, r = c[2] / 255. - .5;
        c[0] = channel(y + 1.402 * r);
        c[1] = channel(y - .344136 * b - .714136 * r);
        c[2] = channel(y + 1.772 * b);
    }
}

// JPEG 2000 with the decoder of the library, for what our own one does not read.
static bool library_samples(Plane *p, Bytes raw, int level, bool indexed, int parts, int *found)
{
    if (!has_jpx_decoder() || raw.len < 12 || raw.len > (256u << 20)) return false;
    fz_alloc_context allocator;
    fz_context *ctx = native_fitz(&allocator);
    if (!ctx) return false;
    bool ok = false;
    struct opj_image *img = NULL;
    fz_var(img);
    fz_var(ok);
    fz_try(ctx)
    {
        fz_opj_lock(ctx);
        // A picture has fewer levels than asked for if this fails.
        int used = level + 1;
        while (!img && used > 0) {
            JpxInput input = {raw.data, raw.len, 0};
            img = read_level(&input, --used, 0, 0, indexed);
        }
        int n = 0, all = img ? (int)img->numcomps : 0;
        ok = img && img->comps && all;
        for (int i = 0; ok && i < all; ++i) {
            struct opj_image_comp *c = img->comps + i;
            ok = c->data && c->dx && c->dy && c->w && c->h && c->prec && c->prec <= 16 && !c->x0 && !c->y0;
            if (!c->alpha) ok = ok && n++ == i;
            // Transparency inside the codestream is only for /SMaskInData,
            // so it has to be opaque.
            else
                for (size_t j = 0, count = (size_t)c->w * c->h; ok && j < count; ++j)
                    ok = c->data[j] == (int)(1u << c->prec) - 1;
        }
        ok = ok && (parts ? n == parts : n == 1 || n == 3 || n == 4) && !img->x0 && !img->y0;
        if (ok) {
            unsigned step = 1u << used;
            p->w = (int)((img->x1 + step - 1) / step);
            p->h = (int)((img->y1 + step - 1) / step);
            p->wide = (double)img->x1 / step;
            p->high = (double)img->y1 / step;
            // The filters keep every second sample in its place, the first one too.
            p->shift = .5 * (1 - 1. / step);
            p->n = n;
            p->bits = 8;
            p->stride = (size_t)p->w * n;
            size_t size = p->stride * p->h;
            ok = reserve(&p->hold, size, MAX_PICTURE);
            p->hold.len = ok ? size : 0;
        }
        for (int i = 0; ok && i < n; ++i) {
            struct opj_image_comp *c = img->comps + i;
            int shift = c->sgnd ? 1 << (c->prec - 1) : 0, top = (int)(1u << c->prec) - 1;
            for (int y = 0; y < p->h; ++y) {
                const int32_t *row = c->data + (size_t)((uint64_t)y * c->h / p->h) * c->w;
                Byte *out = p->hold.data + (size_t)y * p->stride + i;
                for (int x = 0; x < p->w; ++x, out += n) {
                    int v = row[c->w == (unsigned)p->w ? (size_t)x : (size_t)((uint64_t)x * c->w / p->w)] + shift;
                    v = v < 0 ? 0 : v > top ? top : v;
                    *out = (Byte)(indexed || top == 255 ? v
                                  : top > 255           ? v >> (c->prec - 8)
                                                        : (v * 255 + top / 2) / top);
                }
            }
        }
        if (ok && n == 3 && img->color_space == OPJ_CLRSPC_SYCC) from_ycc(p->hold.data, p->hold.len);
        else if (ok && (img->color_space == OPJ_CLRSPC_EYCC ||
                        (n == 3 && (img->comps[1].dx != img->comps[0].dx || img->comps[1].dy != img->comps[0].dy))))
            ok = false;
        if (ok) *found = img->color_space == OPJ_CLRSPC_CMYK ? 4 : n;
    }
    fz_always(ctx)
    {
        if (img) fz_opj_image_destroy(img);
        fz_opj_unlock(ctx);
    }
    fz_catch(ctx)
    {
        fz_report_error(ctx);
        ok = false;
    }
    fz_drop_context(ctx);
    return ok;
}

// JPEG 2000 at the lowest resolution that still has enough samples.
static bool wavelet_samples(Plane *p, Pool *pool, Bytes raw, int level, bool indexed, int parts, int *found)
{
    JpxPicture q;
    Jpx *j = jpx_open(pool, raw, level, indexed, &q);
    if (!j) return library_samples(p, raw, level, indexed, parts, found);
    int n = q.inks;
    bool ok = (parts ? n == parts : n == 1 || n == 3 || n == 4) && !q.x0 && !q.y0 && q.colors != JPX_FOREIGN &&
              (n != 3 || !q.uneven || q.colors == JPX_YCC);
    p->w = q.w;
    p->h = q.h;
    p->wide = q.x1;
    p->high = q.y1;
    p->shift = .5 * (1 - 1. / (1 << q.level));  // as above
    p->n = n;
    p->bits = 8;
    p->stride = (size_t)q.w * n;
    *found = q.colors == JPX_CMYK ? 4 : n;
    if (ok && p->later && n == q.n && q.colors != JPX_YCC) {
        p->jpx = j;
        return true;
    }
    ok = ok && jpx_samples(j, &p->hold);
    jpx_close(j);
    // Transparency inside the codestream is only for /SMaskInData,
    // so it has to be opaque.
    Byte *out = p->hold.data;
    for (size_t i = 0, count = q.n > n ? (size_t)q.w * q.h : 0; ok && i < count; ++i) {
        const Byte *in = p->hold.data + i * q.n;
        for (int k = 0; k < n; ++k) *out++ = in[k];
        for (int k = n; k < q.n; ++k) ok = ok && in[k] == 255;
    }
    if (!ok) {
        discard(&p->hold);
        return false;
    }
    p->hold.len = p->stride * p->h;
    if (n == 3 && q.colors == JPX_YCC) from_ycc(p->hold.data, p->hold.len);
    return true;
}

static void sample_color(const Plane *p, const unsigned *raw, Byte *rgba)
{
    double v[MAX_PARTS], top = (1u << p->bits) - 1;
    bool hidden = p->keyed;
    for (int i = 0; i < p->n; ++i) {
        const double *d = p->decode + 2 * i;
        if (hidden && ((int)raw[i] < p->key[2 * i] || (int)raw[i] > p->key[2 * i + 1])) hidden = false;
        v[i] = d[0] + raw[i] * (d[1] - d[0]) / top;
    }
    if (hidden) {
        memset(rgba, 0, 4);
        return;
    }
    float rgb[3];
    if (p->cube) {
        // The cube has the raw values on its axes. Decode is inside it.
        int at = 0;
        double f[3];
        static const int step[3] = {1, CUBE, CUBE * CUBE};
        for (int i = 0; i < 3; ++i) {
            double u = raw[i] * (CUBE - 1) / top;
            int j = (int)u;
            if (j == CUBE - 1) --j;
            f[i] = u - j;
            at += j * step[i];
        }
        for (int c = 0; c < 3; ++c) {
            double s[4];
            for (int j = 0; j < 4; ++j) {
                const float (*q)[3] = (const float (*)[3])p->cube + at + (j & 1) * step[1] + (j >> 1) * step[2];
                s[j] = q[0][c] + f[0] * (q[1][c] - q[0][c]);
            }
            double a = s[0] + f[1] * (s[1] - s[0]), b = s[2] + f[1] * (s[3] - s[2]);
            rgb[c] = (float)(a + f[2] * (b - a));
        }
    } else tint_color(&p->tint, v, rgb);
    for (int c = 0; c < 3; ++c) rgba[c] = channel(rgb[c]);
    rgba[3] = 255;
}

static bool cube_slice(void *arg, int z, int slot)
{
    (void)slot;
    const Plane *p = arg;
    for (int y = 0; y < CUBE; ++y)
        for (int x = 0; x < CUBE; ++x) {
            double v[3];
            const int at[3] = {x, y, z};
            for (int i = 0; i < 3; ++i)
                v[i] = p->decode[2 * i] + at[i] * (p->decode[2 * i + 1] - p->decode[2 * i]) / (CUBE - 1);
            tint_color(&p->tint, v, p->cube[(z * CUBE + y) * CUBE + x]);
        }
    return true;
}

// Colours of the values of a single component, or a table for three of them.
// natural is the range that the colour space gives to the samples.
static bool plane_colors(Plane *p, File *f, bool mask, Color ink, const double *natural)
{
    if (p->n == 1) {
        p->table = take(&p->arena, 1u << p->bits, sizeof *p->table);
        if (!p->table) return false;
        for (unsigned v = 0; v < 1u << p->bits; ++v) {
            Byte *t = p->table[v];
            if (p->stencil) {
                if (v == p->decode[0]) {
                    t[0] = channel(ink.r);
                    t[1] = channel(ink.g);
                    t[2] = channel(ink.b);
                    t[3] = 255;
                } else memset(t, 0, 4);
            } else if (mask)
                memset(t, channel(p->decode[0] + v * (p->decode[1] - p->decode[0]) / ((1u << p->bits) - 1)), 4);
            else sample_color(p, &v, t);
        }
        return true;
    }
    p->ready = p->n == 3 && p->bits == 8 && !p->keyed && p->tint.linear &&
               !memcmp(natural, p->decode, 6 * sizeof(double));
    if (p->n == 4 && p->bits == 8 && !p->keyed && !memcmp(natural, p->decode, 8 * sizeof(double)))
        p->press = tint_press(&p->tint);
    if (p->n == 3 && p->smooth && !p->tint.linear && (size_t)p->w * p->h > CUBE * CUBE * CUBE) {
        p->cube = take(&p->arena, CUBE * CUBE * CUBE + 1, sizeof *p->cube);
        if (!p->cube || !parallel(file_pool(f), CUBE, cube_slice, p)) return false;
    }
    return true;
}

static bool device_space(Plane *p, File *f, int n)
{
    static const char *const device[] = {"/DeviceGray", "/DeviceRGB", "/DeviceCMYK"};
    const char *text = device[n == 1 ? 0 : n == 3 ? 1 : 2];
    Lexer t = lexer((Bytes){(const Byte *)text, strlen(text)});
    return space_tint(&p->tint, &p->arena, f, object(&t), 255, p->decode) && p->tint.parts == n;
}

// The samples of a picture, of its soft mask or of its stencil mask. across
// and down are its extent on the page in pixels.
static bool load_plane(Plane *p, const Source *s, bool mask, double across, double down, Color ink)
{
    File *f = s->file;
    size_t width = 0, height = 0, depth = 8;
    Obj masked = entry(s, "ImageMask", "IM"), space = entry(s, "ColorSpace", "CS"), decode = entry(s, "Decode", "D");
    Obj bits = entry(s, "BitsPerComponent", "BPC"), filter = entry(s, "Filter", "F"),
        params = entry(s, "DecodeParms", "DP");
    if (!natural(entry(s, "Width", "W"), 65536, &width) || !natural(entry(s, "Height", "H"), 65536, &height) ||
        !width || !height || (masked.kind && !word(masked, "true") && !word(masked, "false")))
        return false;
    p->stencil = word(masked, "true");
    if (p->stencil) {
        // Every engine passes over the colour space of a mask.
        if (bits.kind && bits.num != 1) return false;
        space = (Obj){0};
        depth = 1;
    } else if (bits.kind && (!natural(bits, 16, &depth) || !depth || (depth & (depth - 1)))) return false;

    // Take off the lossless filters in front of a picture codec. A chain
    // without a codec is left to the reader of streams.
    Codec codec = {.transform = -1};
    Bytes raw = s->raw;
    Buffer step[2] = {0};
    int links = 0;
    Obj last = {0}, args = {0};
    for (; links < 9; ++links) {
        Obj one = filter.kind == ARRAY ? resolve(f, item(filter, links)) : links ? (Obj){0} : filter;
        if (!one.kind) break;
        last = one;
    }
    codec.kind = name(last, "DCTDecode") || name(last, "DCT")        ? JPEG_CODEC
                 : name(last, "CCITTFaxDecode") || name(last, "CCF") ? FAX_CODEC
                 : name(last, "JBIG2Decode")                         ? BILEVEL_CODEC
                 : name(last, "JPXDecode")                           ? WAVELET_CODEC
                                                                     : NO_CODEC;
    bool ok = links < 9, simple = !codec.kind && !s->brief;
    for (int i = 0; ok && !simple && i < links; ++i) {
        Obj one = filter.kind == ARRAY ? resolve(f, item(filter, i)) : filter;
        args = params.kind == ARRAY ? resolve(f, item(params, i)) : links == 1 ? params : (Obj){0};
        if (word(args, "null")) args = (Obj){0};
        ok = one.kind == NAME && (!args.kind || args.kind == DICT) &&
             (links == 1 || !params.kind || params.kind == ARRAY);
        if (!ok || (codec.kind && i == links - 1)) break;
        Buffer *next = step + (i & 1);
        discard(next);
        ok = apply_filter(f, one, args, raw, next, MAX_PICTURE);
        raw = bytes(next);
    }
    if (codec.kind == JPEG_CODEC)
        ok = ok && whole(f, args, "ColorTransform", -1, &codec.transform) && codec.transform >= -1 &&
             codec.transform <= 1;
    else if (codec.kind == FAX_CODEC) {
        ok = ok && whole(f, args, "K", 0, &codec.k) && whole(f, args, "Columns", 1728, &codec.cols) &&
             whole(f, args, "Rows", 0, &codec.rows) && flag(f, args, "EndOfLine", 0, &codec.eol) &&
             flag(f, args, "EncodedByteAlign", 0, &codec.align) && flag(f, args, "EndOfBlock", 1, &codec.end) &&
             flag(f, args, "BlackIs1", 0, &codec.black) && codec.cols == (int)width && codec.rows >= 0;
    }
    if ((codec.kind == FAX_CODEC || codec.kind == BILEVEL_CODEC) && !bits.kind) depth = 1;
    if (codec.kind == WAVELET_CODEC && p->stencil) ok = false;
    // There is nothing to see of a JPEG picture that never starts.
    p->empty = ok && !mask && codec.kind == JPEG_CODEC && raw.len && !find(raw.data, raw.data + raw.len, "\377\330");
    if (p->empty) {
        discard(step);
        discard(step + 1);
        return true;
    }

    // Samples per pixel decide how far a codec may reduce the picture. Wavelets
    // are good filters, so that 1.5 are enough. JPEG only averages: 3.
    double ratio = fmin(width / fmax(across, 1), height / fmax(down, 1)) / 3;
    int level = 0, found = 0;
    while (level < 5 && ratio >= (codec.kind == WAVELET_CODEC ? 1 : 2) << level) ++level;
    Obj key = mask || p->stencil ? (Obj){0} : entry(s, "Mask", "Mask");
    p->keyed = key.kind == ARRAY && !entry(s, "SMask", "SMask").kind;

    // The colour space first. It tells the number of components.
    int order = 1, n = 1;
    if (!ok) (void)0;
    else if (p->stencil) p->decode[1] = 1;
    else if (mask) {
        // The colour space of a mask can only be gray. Its values are the opacity.
        p->decode[1] = 1;
        Obj type = space.kind == ARRAY ? resolve(f, item(space, 0)) : space;
        ok = !space.kind || name(type, "DeviceGray") || name(type, "CalGray") || name(type, "G") ||
             (name(type, "ICCBased") && get(f, resolve(f, item(space, 1)), "N").num == 1);
    } else if (space.kind) {
        order = space_tint(&p->tint, &p->arena, f, space, (double)((1u << depth) - 1), p->decode);
        n = p->tint.parts;
        p->smooth = order == 3;
        ok = order != 0 && n >= 1 && n <= MAX_PARTS;
    } else ok = codec.kind == WAVELET_CODEC;
    double natural_range[2 * MAX_PARTS];
    memcpy(natural_range, p->decode, sizeof natural_range);

    if (!ok) (void)0;
    else if (codec.kind == WAVELET_CODEC) {
        ok = wavelet_samples(p, file_pool(f), raw, order == 2 || p->keyed ? 0 : level, order == 2,
                             space.kind || mask ? n : 0, &found);
        if (ok && !space.kind && !mask) {
            ok = (found != 4 || !field(catalog(f), "OutputIntents").kind) && found == p->n && device_space(p, f, found);
        }
        // By ISO 32000-2, 7.4.9 /Decode only holds for masks here. But programs write
        // it and readers follow it, except for the numbers of a palette.
        if (ok && order == 2) {
            for (int i = 0; i < 2; ++i) p->decode[i] = 255 * i;
            decode = (Obj){0};
        }
        memcpy(natural_range, p->decode, sizeof natural_range);
        depth = 8;
    } else {
        int jw, jh, jn;
        p->w = (int)width;
        p->h = (int)height;
        p->wide = p->w;
        p->high = p->h;
        if (codec.kind == JPEG_CODEC) {
            ok = jpeg_size(raw, &jw, &jh, &jn) && jw == p->w && jh == p->h && jn == n && !p->stencil &&
                 (!bits.kind || depth == 8);
            codec.level = level > 3 ? 3 : level;
            if (order == 2 || p->keyed) codec.level = 0;
            int unit = 1 << codec.level;
            p->w = (p->w + unit - 1) / unit;
            p->h = (p->h + unit - 1) / unit;
            p->wide /= unit;
            p->high /= unit;
            depth = 8;
        } else if (codec.kind) ok = depth == 1 && n == 1;
        else ok = p->stencil || bits.kind;
        p->n = n;
        p->bits = (int)depth;
        p->stride = ((size_t)p->w * n * depth + 7) / 8;
        size_t size = p->stride * p->h;
        p->taken = size;
        ok = ok && size <= MAX_PICTURE;
        if (ok && codec.kind == BILEVEL_CODEC) {
            Jbig2Status status = jbig2_decode(f, s->dict, raw, p->w, p->h, &p->hold);
            p->empty = status == JBIG2_EMPTY && !mask;
            ok = p->empty || (status == JBIG2_OK && p->hold.len == size);
        } else if (ok && codec.kind) {
            ok = reserve(&p->hold, size, size) && run_codec(&codec, raw, p->hold.data, size);
            p->hold.len = size;
        } else if (ok && simple) {
            // Some files have a line end or a few more rows behind the samples.
            ok = decode_stream(f, s->dict, &p->hold, size + size / 8 + 65536) && p->hold.len >= size;
        } else if (ok) {
            ok = raw.len >= size && append(&p->hold, raw.data, size, size);
        }
    }
    discard(step);
    discard(step + 1);
    if (!ok || p->empty) return ok;

    if (decode.kind && number_list(f, decode, p->decode, 2 * p->n) != 2 * p->n) return false;
    for (int i = 0; i < 2 * p->n; ++i)
        if (!(fabs(p->decode[i]) < 1e6)) return false;
    if (p->stencil && !((p->decode[0] == 0 && p->decode[1] == 1) || (p->decode[0] == 1 && p->decode[1] == 0)))
        return false;
    if (p->keyed) {
        double v[2 * MAX_PARTS];
        if (depth == 16 || number_list(f, key, v, 2 * p->n) != 2 * p->n) return false;
        for (int i = 0; i < 2 * p->n; ++i) p->key[i] = (int)limited(v[i], 0, 65535);
    }
    if (depth == 16) {
        // Eight bits are more than the page can show.
        Byte *b = p->hold.data;
        size_t row = (size_t)p->w * p->n;
        for (int y = 0; y < p->h; ++y)
            for (size_t x = 0; x < row; ++x) b[y * row + x] = b[y * p->stride + 2 * x];
        p->stride = row;
        p->bits = 8;
    }
    p->data = p->hold.data;
    return plane_colors(p, f, mask, ink, natural_range);
}

static void drop_plane(Plane *p)
{
    jpx_close(p->jpx);
    discard(&p->hold);
    reset(&p->arena);
}

// All samples of a wavelet picture
static bool fetch_plane(Plane *p)
{
    if (!p->jpx) return true;
    bool ok = jpx_samples(p->jpx, &p->hold);
    jpx_close(p->jpx);
    p->jpx = NULL;
    p->data = p->hold.data;
    return ok;
}

static inline unsigned sample_at(const Plane *p, const Byte *row, size_t i)
{
    if (p->bits == 8) return row[i];
    size_t bit = i * p->bits;
    return (row[bit >> 3] >> (8 - p->bits - (bit & 7))) & ((1u << p->bits) - 1);
}

static void press_colors(const Plane *p, const Byte *row, int a, int b, Byte *q)
{
    enum { MANY = 256 };
    uint16_t rgb[3 * MANY];
    for (int x = a, n; x < b; x += n) {
        n = b - x < MANY ? b - x : MANY;
        press_row(p->press, row + 4 * (size_t)x, rgb, n);
        for (int i = 0; i < n; ++i, q += 4) {
            for (int c = 0; c < 3; ++c) q[c] = (Byte)((rgb[3 * i + c] + 128) / 257);
            q[3] = 255;
        }
    }
}

// Linear between the eight corners of a cell. One float more than a corner has is read.
static void cube_colors(const Plane *p, const Byte *row, int a, int b, Byte *q)
{
    for (int x = a; x < b; ++x, q += 4) {
        const Byte *v = row + 3 * (size_t)x;
        if (x > a && !memcmp(v, v - 3, 3)) {
            memcpy(q, q - 4, 4);
            continue;
        }
        int at[3];
        float f[3];
        for (int i = 0; i < 3; ++i) {
            at[i] = v[i] == 255 ? CUBE - 2 : v[i] * (CUBE - 1) / 255;
            f[i] = (float)(v[i] * (CUBE - 1) - at[i] * 255) * (1 / 255.f);
        }
        const float (*from)[3] = (const float (*)[3])p->cube + (at[2] * CUBE + at[1]) * CUBE + at[0];
        Four s[4];
        for (int j = 0; j < 4; ++j) {
            Four u, w;
            memcpy(&u, from + (j & 1) * CUBE + (j >> 1) * CUBE * CUBE, sizeof u);
            memcpy(&w, from + (j & 1) * CUBE + (j >> 1) * CUBE * CUBE + 1, sizeof w);
            s[j] = u + f[0] * (w - u);
        }
        s[0] += f[1] * (s[1] - s[0]);
        s[2] += f[1] * (s[3] - s[2]);
        s[0] += f[2] * (s[2] - s[0]);
        for (int c = 0; c < 3; ++c) q[c] = channel(s[0][c]);
        q[3] = 255;
    }
}

// Samples from column a to b as premultiplied RGBA
static void sample_colors(const Plane *p, const Byte *row, int a, int b, Byte *q)
{
    if (p->table)
        for (int x = a; x < b; ++x, q += 4) memcpy(q, p->table[sample_at(p, row, (size_t)x)], 4);
    else if (p->ready)
        for (int x = a; x < b; ++x, q += 4) {
            q[0] = row[3 * x];
            q[1] = row[3 * x + 1];
            q[2] = row[3 * x + 2];
            q[3] = 255;
        }
    else if (p->press) press_colors(p, row, a, b, q);
    else if (p->cube && p->bits == 8 && !p->keyed) cube_colors(p, row, a, b, q);
    else {
        unsigned v[MAX_PARTS] = {0}, last[MAX_PARTS] = {0};
        size_t size = (size_t)p->n * sizeof *v;
        for (int x = a; x < b; ++x, q += 4) {
            for (int i = 0; i < p->n; ++i) v[i] = sample_at(p, row, (size_t)x * p->n + i);
            if (x > a && !memcmp(v, last, size)) {
                memcpy(q, q - 4, 4);
                continue;
            }
            sample_color(p, v, q);
            memcpy(last, v, size);
        }
    }
}

static void sample_row(const Plane *p, int y, int a, int b, Byte *q)
{ sample_colors(p, p->data + (size_t)y * p->stride, a, b, q); }

// Which samples a pixel of one axis takes, and how much of each.
typedef struct {
    int first, count, at;
} Tap;
typedef struct {
    Tap *tap;
    float *weight;
    int from, to, lo, hi;
} Axis;

// Pixels from..to of the device. The picture covers lo..hi. Sample s begins
// at origin+s/scale. The weights add up to the covered part of the pixel, or
// to one if the axis belongs to a mask with its own grid.
static bool axis_load(Axis *a, int from, int to, double lo, double hi, double origin, double scale, int cells,
                      double extent, bool smooth, bool unit)
{
    *a = (Axis){.from = from, .to = to, .lo = cells};
    a->tap = mem_zero((size_t)(to - from), sizeof *a->tap);
    if (!a->tap) return false;
    size_t total = 0;
    for (int pass = 0; pass < 2; ++pass) {
        if (pass) {
            a->weight = mem_new(total ? total : 1, sizeof *a->weight);
            if (!a->weight) return false;
            total = 0;
        }
        for (int p = from; p < to; ++p) {
            double u = fmax(p, lo), v = fmin(p + 1, hi), cover = v - u;
            if (!(cover > 0)) continue;
            Tap t = {.at = (int)total};
            double s = (u - origin) * scale, e = (v - origin) * scale;
            if (s > e) {
                double k = s;
                s = e;
                e = k;
            }
            s = limited(s, 0, extent);
            e = limited(e, 0, extent);
            if (smooth && e - s < 1) {
                double c = limited(.5 * (s + e) - .5, 0, cells - 1), f = c - floor(c);
                t.first = (int)c;
                t.count = f > 0 ? 2 : 1;
                if (pass) {
                    a->weight[total] = (float)((1 - f) * (unit ? 1 : cover));
                    if (t.count == 2) a->weight[total + 1] = (float)(f * (unit ? 1 : cover));
                }
            } else {
                t.first = (int)fmin(floor(s), cells - 1);
                int last = (int)fmin(ceil(e), cells);
                if (last <= t.first) last = t.first + 1;
                t.count = last - t.first;
                double k = e - s > 1e-9 ? (unit ? 1 : cover) / (e - s) : 0;
                if (pass)
                    for (int i = 0; i < t.count; ++i)
                        a->weight[total + (size_t)i] =
                            (float)(k      ? k * fmax(0, fmin(e, t.first + i + 1) - fmax(s, t.first + i))
                                    : i    ? 0
                                    : unit ? 1
                                           : cover);
            }
            total += (size_t)t.count;
            if (total > INT32_MAX) return false;
            if (!pass) continue;
            a->tap[p - from] = t;
            if (t.first < a->lo) a->lo = t.first;
            if (t.first + t.count > a->hi) a->hi = t.first + t.count;
        }
    }
    return true;
}

static void axis_drop(Axis *a)
{
    mem_free(a->tap);
    mem_free(a->weight);
}

// The same weights with 16 bits. opacity is that of a pixel which is covered as a whole.
static bool comb_load(Comb *c, const Axis *a, int cells, double lo, double hi, double opacity)
{
    int n = a->to - a->from, all = (n + 3) & ~3, most = 4, begin = n, end = 0;
    for (int i = 0; i < n; ++i) {
        if (!a->tap[i].count) continue;
        if (a->tap[i].count > most) most = a->tap[i].count;
        if (!end) begin = i;
        end = i + 1;
    }
    int taps = most > 4 ? (most + 7) & ~7 : 4, last = cells > taps ? cells - taps : 0;
    *c = (Comb){.n = n, .taps = taps, .lo = a->lo, .hi = a->hi};
    c->first = mem_zero((size_t)all, sizeof *c->first);
    c->weight = mem_zero((size_t)all * taps, sizeof *c->weight);
    c->cover = mem_zero((size_t)all, sizeof *c->cover);
    if (!c->first || !c->weight || !c->cover) return false;
    for (int i = begin; i < end; ++i) {
        const Tap *t = a->tap + i;
        const float *from = a->weight + t->at;
        int p = a->from + i, before = 0, full = -1;
        c->first[i] = t->first < last ? t->first : last;
        int16_t *w = c->weight + (size_t)i * taps + (t->first - c->first[i]);
        double sum = 0;
        for (int k = 0; k < t->count; ++k) {
            int now = (int)lrint(fmin(sum += from[k], 1) * 32768);
            w[k] = (int16_t)(now - before < INT16_MAX ? now - before : INT16_MAX);
            if (w[k] == INT16_MAX) full = k;
            before = now;
        }
        // There is no room for a whole one. It has the pixel to itself.
        for (int k = 0; full >= 0 && k < t->count; ++k) w[k] = k == full ? INT16_MAX : 0;
        c->cover[i] = (int16_t)fmin(lrint((fmin(p + 1, hi) - fmax(p, lo)) * opacity * 32768), INT16_MAX);
    }
    // Pixels beside the picture count as its ends.
    for (int i = 0; end && i < begin; ++i) c->first[i] = c->first[begin];
    for (int i = end; end && i < all; ++i) c->first[i] = c->first[end - 1];
    return true;
}

static void comb_drop(Comb *c)
{
    mem_free(c->first);
    mem_free(c->weight);
    mem_free(c->cover);
}

typedef struct {
    const Plane *picture, *mask;  // both are reduced each for itself
    Axis x, y, mx, my;            // columns and rows of samples
    bool turned, smooth;          // turned: a column of samples is a row of the page
    double opacity;
    Frame *im;
    int left, top, w, h;   // window of the page
    const uint64_t *bits;  // 8x8 points of each pixel inside the clip
    // For pictures that are not upright:
    Matrix inverse, mask_inverse;  // page to cells
    Byte *cells, *mask_cells;
    Box area, mask_area;  // which cells there are
    Byte **scratch;
    float **sum;
} Lay;

static inline void blend_pixel(const Lay *l, int px, int py, const float *rgba, float extra)
{
    double k = l->opacity * extra;
    if (l->bits) k *= __builtin_popcountll(l->bits[(size_t)(py - l->top) * l->w + (px - l->left)]) / 64.;
    double a = k * rgba[3] / 255;
    if (!(a > 0)) return;
    if (a > 1) a = 1;
    Byte *dst = l->im->data + 3 * ((size_t)py * l->im->w + px);
    for (int c = 0; c < 3; ++c) dst[c] = channel((k * rgba[c] + (1 - a) * dst[c]) / 255);
}

// The parts of a tap with a zero and with a one below it, for single bits.
// All its weights but the outer two are equal.
static inline void bit_shares(const Byte *row, const Tap *t, const float *w, float part[2])
{
    size_t a = (size_t)t->first, b = a + (size_t)t->count - 1;
    part[0] = part[1] = 0;
    if (t->count < 1) return;
    part[row[a >> 3] >> (7 - (a & 7)) & 1] = w[0];
    if (a++ == b) return;
    part[row[b >> 3] >> (7 - (b & 7)) & 1] += w[t->count - 1];
    size_t inside = b - a, on = 0;
    while (a < b) {
        if (!(a & 7) && b - a >= 64) {
            uint64_t v;
            memcpy(&v, row + (a >> 3), 8);
            on += (size_t)__builtin_popcountll(v);
            a += 64;
        } else {
            size_t end = (a | 7) + 1 < b ? (a | 7) + 1 : b;
            on += (size_t)__builtin_popcount((row[a >> 3] & (255u >> (a & 7))) >> (7 - ((end - 1) & 7)));
            a = end;
        }
    }
    if (inside) {
        part[0] += (float)(inside - on) * w[1];
        part[1] += (float)on * w[1];
    }
}

// One row of the picture's own frame, with exact areas.
static bool lay_row(void *arg, int row, int slot)
{
    Lay *l = arg;
    const Tap *t = l->y.tap + row;
    int cols = l->x.to - l->x.from;
    if (!t->count) return true;
    if (!l->scratch[slot]) {
        size_t wide = (size_t)(l->x.hi - l->x.lo);
        if (l->mask && (size_t)(l->mx.hi - l->mx.lo) > wide) wide = (size_t)(l->mx.hi - l->mx.lo);
        l->scratch[slot] = mem_new(wide + 1, 4);
        l->sum[slot] = mem_new((size_t)cols * 5, sizeof(float));
    }
    Byte *line = l->scratch[slot];
    float *sum = l->sum[slot];
    if (!line || !sum) return false;
    float *soft = sum + 4 * (size_t)cols;
    memset(sum, 0, (size_t)cols * 5 * sizeof(float));
    for (int j = 0; j < t->count; ++j) {
        float wy = l->y.weight[t->at + j];
        if (!wy) continue;
        const Plane *p = l->picture;
        if (p->bits == 1 && p->table) {
            const Byte *data = p->data + (size_t)(t->first + j) * p->stride;
            for (int i = 0; i < cols; ++i) {
                float part[2];
                bit_shares(data, l->x.tap + i, l->x.weight + l->x.tap[i].at, part);
                for (int m = 0; m < 4; ++m)
                    sum[4 * i + m] += wy * (part[0] * p->table[0][m] + part[1] * p->table[1][m]);
            }
            continue;
        }
        sample_row(p, t->first + j, l->x.lo, l->x.hi, line);
        for (int i = 0; i < cols; ++i) {
            const Tap *u = l->x.tap + i;
            const float *w = l->x.weight + u->at;
            const Byte *q = line + 4 * (size_t)(u->first - l->x.lo);
            float c[4] = {0};
            for (int k = 0; k < u->count; ++k, q += 4)
                for (int m = 0; m < 4; ++m) c[m] += w[k] * q[m];
            for (int m = 0; m < 4; ++m) sum[4 * i + m] += wy * c[m];
        }
    }
    if (l->mask) {
        const Tap *v = l->my.tap + row;
        for (int j = 0; j < v->count; ++j) {
            const Byte *data = l->mask->data + (size_t)(v->first + j) * l->mask->stride;
            float wy = l->my.weight[v->at + j];
            for (int i = 0; i < cols; ++i) {
                const Tap *u = l->mx.tap + i;
                if (l->mask->bits == 1) {
                    float part[2];
                    bit_shares(data, u, l->mx.weight + u->at, part);
                    soft[i] += wy * (part[0] * l->mask->table[0][3] + part[1] * l->mask->table[1][3]);
                    continue;
                }
                float c = 0;
                for (int k = 0; k < u->count; ++k)
                    c += l->mx.weight[u->at + k] * l->mask->table[sample_at(l->mask, data, (size_t)(u->first + k))][3];
                soft[i] += wy * c;
            }
        }
    }
    int fixed_at = l->y.from + row;
    for (int i = 0; i < cols; ++i) {
        int at = l->x.from + i;
        blend_pixel(l, l->turned ? fixed_at : at, l->turned ? at : fixed_at, sum + 4 * i, l->mask ? soft[i] / 255 : 1);
    }
    return true;
}

static bool plain_colors(const Plane *p)
{
    if (p->ready) return true;
    for (int v = 0; p->n == 1 && v < 256; ++v) {
        const Byte *t = p->table[v];
        if (t[0] != v || t[1] != v || t[2] != v || t[3] != 255) return false;
    }
    return p->n == 1;
}

// Rows of a wavelet picture in RGB, by way of bytes
static void row_colors(const void *space, const int16_t *const in[], int16_t *const out[3], int a, int b)
{
    enum { MANY = 256 };
    const Plane *p = space;
    Byte raw[MANY * MAX_PARTS], rgba[4 * MANY];
    for (int x = a, n; x < b; x += n) {
        n = b - x < MANY ? b - x : MANY;
        for (int i = 0; i < p->n; ++i)
            for (int k = 0; k < n; ++k) raw[k * p->n + i] = (Byte)((in[i][x + k] + 8) >> 4);
        sample_colors(p, raw, 0, n, rgba);
        for (int c = 0; c < 3; ++c)
            for (int k = 0; k < n; ++k) out[c][x + k] = (int16_t)(rgba[4 * k + c] << 4);
    }
}

// A mask whose values are just what they are, or single bits one of which is transparent
static bool plain_mask(const Plane *p)
{
    int a = p->table[0][3], b = p->table[1][3];
    return p->bits == 8 || (p->bits == 1 && a + b == 255 && (!a || !b));
}

// A wavelet picture goes to the page row by row, without ever being there as a whole.
static bool lay_wavelets(Pool *pool, const Lay *l, const double box[4])
{
    const Plane *p = l->picture, *m = l->mask;
    ptrdiff_t line = 3 * (ptrdiff_t)l->im->w;
    RowPicture r = {.jpx = p->jpx,
                    .parts = p->n,
                    .colors = plain_colors(p) ? NULL : row_colors,
                    .space = p,
                    .twice = l->smooth,
                    .inside = l->bits,
                    .page = l->im->data + l->top * line + 3 * (ptrdiff_t)l->left,
                    .across = l->turned ? line : 3,
                    .down = l->turned ? 3 : line};
    int16_t opacity[256];
    bool ok = comb_load(&r.x, &l->x, p->w, box[0], box[1], l->opacity) &&
              comb_load(&r.y, &l->y, p->h, box[2], box[3], 1);
    if (ok && m) {
        r.mask.data = m->data;
        r.mask.stride = m->stride;
        r.mask.off = m->table[0][3];
        ok = comb_load(&r.mask.x, &l->mx, m->w, box[0], box[1], 1) &&
             comb_load(&r.mask.y, &l->my, m->h, box[2], box[3], 1);
        for (int v = 0; m->bits == 8 && v < 256; ++v) opacity[v] = (int16_t)(m->table[v][3] << 7 | m->table[v][3] >> 1);
        if (m->bits == 8) r.mask.opacity = opacity;
    }
    ok = ok && lay_rows(pool, &r);
    comb_drop(&r.x);
    comb_drop(&r.y);
    comb_drop(&r.mask.x);
    comb_drop(&r.mask.y);
    return ok;
}

typedef struct {
    const Plane *p;
    Box area;
    int kx, ky;
    Byte *out;
    Byte **scratch;
} Shrink;

// Mean colours of kx by ky samples.
static bool shrink_row(void *arg, int row, int slot)
{
    Shrink *s = arg;
    int cols = (int)(s->area.x1 - s->area.x0), cy = (int)s->area.y0 + row;
    int a = (int)s->area.x0 * s->kx, b = (int)fmin(s->area.x1 * s->kx, s->p->w);
    int y0 = cy * s->ky, y1 = (int)fmin((cy + 1.) * s->ky, s->p->h);
    Byte *out = s->out + 4 * (size_t)cols * row;
    if (s->kx == 1 && s->ky == 1) {
        sample_row(s->p, y0, a, b, out);
        return true;
    }
    if (!s->scratch[slot]) s->scratch[slot] = mem_new((size_t)(b - a) + 4 * (size_t)cols, 4);
    if (!s->scratch[slot]) return false;
    uint32_t *sum = (uint32_t *)s->scratch[slot];
    Byte *line = (Byte *)(sum + 4 * (size_t)cols);
    memset(sum, 0, 4 * (size_t)cols * sizeof *sum);
    for (int y = y0; y < y1; ++y) {
        sample_row(s->p, y, a, b, line);
        const Byte *q = line;
        for (int i = 0; i < cols; ++i)
            for (int x = 0, n = (int)fmin(s->kx, b - a - (double)i * s->kx); x < n; ++x, q += 4)
                for (int c = 0; c < 4; ++c) sum[4 * i + c] += q[c];
    }
    for (int i = 0; i < cols; ++i) {
        uint32_t n = (uint32_t)(fmin(s->kx, b - a - (double)i * s->kx) * (y1 - y0));
        for (int c = 0; c < 4; ++c) out[4 * i + c] = (Byte)((sum[4 * i + c] + n / 2) / n);
    }
    return true;
}

static inline void cell_color(const Byte *cells, Box area, Point q, bool smooth, float *sum, float weight)
{
    int x0 = (int)area.x0, y0 = (int)area.y0, x1 = (int)area.x1, y1 = (int)area.y1;
    size_t w = (size_t)(x1 - x0);
    if (!smooth) {
        int x = (int)floor(q.x), y = (int)floor(q.y);
        x = x < x0 ? x0 : x >= x1 ? x1 - 1 : x;
        y = y < y0 ? y0 : y >= y1 ? y1 - 1 : y;
        const Byte *c = cells + 4 * ((size_t)(y - y0) * w + (size_t)(x - x0));
        for (int i = 0; i < 4; ++i) sum[i] += weight * c[i];
        return;
    }
    double u = limited(q.x - .5, x0, x1 - 1), v = limited(q.y - .5, y0, y1 - 1);
    int x = (int)u, y = (int)v;
    float fx = (float)(u - x), fy = (float)(v - y);
    const Byte *c = cells + 4 * ((size_t)(y - y0) * w + (size_t)(x - x0));
    size_t dx = fx > 0 ? 4 : 0, dy = fy > 0 ? 4 * w : 0;
    for (int i = 0; i < 4; ++i)
        sum[i] += weight *
                  ((1 - fy) * (c[i] + fx * (c[i + dx] - c[i])) + fy * (c[i + dy] + fx * (c[i + dy + dx] - c[i + dy])));
}

// One row of the page for a picture in any position, from 64 points in
// pixels on its outline and 16 in those within.
static bool lay_points(void *arg, int row, int slot)
{
    (void)slot;
    const Lay *l = arg;
    for (int x = 0; x < l->w; ++x) {
        uint64_t word = l->bits[(size_t)row * l->w + x];
        if (!word) continue;
        float sum[4] = {0}, weight = 1 / 64.f;
        if (word == ~UINT64_C(0)) {
            word = UINT64_C(0x0055005500550055);
            weight = 1 / 16.f;
        }
        double nudge = weight > 1 / 64.f ? 1 : .5;
        while (word) {
            int bit = __builtin_ctzll(word);
            word &= word - 1;
            double px = l->left + x + ((bit & 7) + nudge) / 8, py = l->top + row + ((bit >> 3) + nudge) / 8;
            if (!l->mask) {
                cell_color(l->cells, l->area, map(l->inverse, px, py), l->smooth, sum, weight);
                continue;
            }
            float c[4] = {0}, m[4] = {0};
            cell_color(l->cells, l->area, map(l->inverse, px, py), l->smooth, c, 1);
            cell_color(l->mask_cells, l->mask_area, map(l->mask_inverse, px, py), l->smooth, m, 1);
            for (int i = 0; i < 4; ++i) sum[i] += weight * c[i] * m[3] / 255;
        }
        double k = l->opacity, a = fmin(1, k * sum[3] / 255);
        if (!(a > 0)) continue;
        Byte *dst = l->im->data + 3 * ((size_t)(l->top + row) * l->im->w + l->left + x);
        for (int c = 0; c < 3; ++c) dst[c] = channel((k * sum[c] + (1 - a) * dst[c]) / 255);
    }
    return true;
}

// Cells of at least half a pixel, only where the page shows them.
static bool shrink(Pool *pool, const Plane *p, Matrix place, Box seen, Byte **cells, Box *area, Matrix *inverse)
{
    double sx = p->wide / fmax(hypot(place.a, place.b), 1e-9), sy = p->high / fmax(hypot(place.c, place.d), 1e-9);
    int kx = (int)limited(sx / 2, 1, 1024), ky = (int)limited(sy / 2, 1, 1024);
    Matrix back;
    if (!invert(place, &back)) return false;
    // From the unit square, whose first row of samples is at the top.
    *inverse = concat((Matrix){p->wide / kx, 0, 0, -p->high / ky, p->shift / kx, (p->high + p->shift) / ky}, back);
    Box b = mapped_box(*inverse, seen);
    int cols = (p->w + kx - 1) / kx, rows = (p->h + ky - 1) / ky;
    b.x0 = limited(floor(b.x0) - 1, 0, cols - 1);
    b.x1 = limited(ceil(b.x1) + 1, b.x0 + 1, cols);
    b.y0 = limited(floor(b.y0) - 1, 0, rows - 1);
    b.y1 = limited(ceil(b.y1) + 1, b.y0 + 1, rows);
    *area = b;
    double count = (b.x1 - b.x0) * (b.y1 - b.y0);
    if (count > (128u << 20)) return false;
    int threads = pool_threads(pool);
    Shrink job = {.p = p, .area = b, .kx = kx, .ky = ky};
    job.out = *cells = mem_new((size_t)count, 4);
    job.scratch = mem_zero((size_t)threads, sizeof *job.scratch);
    bool ok = job.out && job.scratch && parallel(pool, (int)(b.y1 - b.y0), shrink_row, &job);
    if (job.scratch)
        for (int i = 0; i < threads; ++i) mem_free(job.scratch[i]);
    mem_free(job.scratch);
    return ok;
}

// Points of a window inside every clip of a picture that is not a rectangle, and
// inside its own outline.
static bool clip_bits(uint64_t *bits, int w, int h, const Placed *op, Matrix shift, bool outline)
{
    size_t count = (size_t)w * h;
    uint64_t *other = mem_new(count, sizeof *other);
    if (!other) return false;
    memset(bits, 255, count * sizeof *bits);
    bool ok = true;
    int budget = 128;
    if (outline) {
        Builder b = {0};
        memset(bits, 0, count * sizeof *bits);
        ok = rectangle(&b, 0, 0, 1, 1) && mark_coverage(bits, w, h, view_path(&b), concat(shift, op->ctm), false);
        clear_path(&b);
    }
    for (const Clip *c = op->draw->clip; ok && c; c = c->parent) {
        Matrix m = concat(op->base, c->ctm);
        Box box;
        if (axial(m) && path_box(c->path, &box)) continue;
        memset(other, 0, count * sizeof *other);
        ok = --budget >= 0 && mark_coverage(other, w, h, c->path, concat(shift, m), c->even);
        for (size_t i = 0; ok && i < count; ++i) bits[i] &= other[i];
    }
    mem_free(other);
    return ok;
}

// The page's own rectangle cuts pixels, too, if it lies between them.
static void box_bits(uint64_t *bits, int w, int h, Box b)
{
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            if (b.x0 <= x && x + 1 <= b.x1 && b.y0 <= y && y + 1 <= b.y1) continue;
            uint64_t keep = 0;
            for (int i = 0; i < 64; ++i) {
                double px = x + ((i & 7) + .5) / 8, py = y + ((i >> 3) + .5) / 8;
                if (px >= b.x0 && px < b.x1 && py >= b.y0 && py < b.y1) keep |= UINT64_C(1) << i;
            }
            bits[(size_t)y * w + x] &= keep;
        }
}

bool picture_layer(File *file, Frame *im, const Placed *op)
{
    const Draw *d = op->draw;
    Ink ink = d->ink;
    Matrix m = op->ctm;
    Box bounds, unit = mapped_box(m, (Box){0, 0, 1, 1});
    if (ink.mode != NORMAL || ink.mask || ink.pattern || !matrix_ok(m)) return false;
    double across = hypot(m.a, m.b), down = hypot(m.c, m.d);
    if (!(across > 0 && down > 0) || across > 1e7 || down > 1e7) return false;
    int others = picture_clip(op, &bounds);
    if (others < 0) return false;
    bool upright = axial(m);
    bounds = intersect(intersect(bounds, unit), (Box){0, 0, im->w, im->h});
    if (!nonempty(bounds)) return true;
    Lay l = {.im = im, .opacity = ink.alpha, .turned = upright && !m.a};
    l.left = (int)floor(bounds.x0);
    l.top = (int)floor(bounds.y0);
    l.w = (int)ceil(bounds.x1) - l.left;
    l.h = (int)ceil(bounds.y1) - l.top;
    if ((double)l.w * l.h > (64u << 20)) return false;

    Plane picture = {0}, mask = {0};
    uint64_t *bits = NULL;
    Pool *pool = file_pool(file);
    int threads = pool_threads(pool);
    bool ok, masked = false, smooth = false;
    if (d->samples) {
        const Samples *a = d->samples;
        picture = (Plane){.w = a->w,
                          .h = a->h,
                          .n = a->n,
                          .bits = a->bits,
                          .wide = a->w,
                          .high = a->h,
                          .stride = a->stride,
                          .data = a->raw.data,
                          .stencil = a->stencil,
                          .keyed = a->keyed};
        memcpy(picture.key, a->key, sizeof a->key);
        double natural[8] = {0, 1, 0, 1, 0, 1, 0, 1};
        ok = a->stencil || device_space(&picture, file, a->n);
        memcpy(picture.decode, a->decode, sizeof a->decode);
        ok = ok && plane_colors(&picture, file, false, ink.color, natural);
    } else {
        Obj dict = d->resource, soft = get(file, dict, "SMask"), hard = get(file, dict, "Mask");
        Source s = {.file = file, .dict = dict};
        smooth = word(get(file, dict, "Interpolate"), "true");
        Obj inside = get(file, dict, "SMaskInData");
        picture.later = upright;
        ok = dict.kind == DICT && (!inside.kind || inside.num == 0) && stream_payload(file, dict, &s.raw) &&
             load_plane(&picture, &s, false, across, down, ink.color);
        if (soft.kind != DICT) soft = (Obj){0};
        if (!soft.kind && hard.kind == DICT) soft = hard;
        masked = ok && soft.kind && !picture.stencil && !picture.empty;
        if (masked) {
            Source t = {.file = file, .dict = soft};
            bool stencil = word(get(file, soft, "ImageMask"), "true");
            ok = !field(soft, "Matte").kind && (hard.kind != DICT || soft.raw.data != hard.raw.data || stencil) &&
                 stream_payload(file, soft, &t.raw) && load_plane(&mask, &t, true, across, down, (Color){0});
        }
    }
    if (ok && picture.empty) {
        drop_plane(&picture);
        return true;
    }
    if (ok) {
        l.picture = &picture;
        if (masked) l.mask = &mask;
        // Smoothing is for pictures with fewer samples than pixels.
        l.smooth = smooth && picture.wide < across && picture.high < down;
        if (!picture.jpx || picture.keyed || (masked && !plain_mask(&mask))) ok = fetch_plane(&picture);
    }
    if (ok && (others || !upright)) {
        Matrix shift = {1, 0, 0, 1, -l.left, -l.top};
        bits = mem_new((size_t)l.w * l.h, sizeof *bits);
        ok = bits && clip_bits(bits, l.w, l.h, op, shift, !upright);
        if (ok && !upright) box_bits(bits, l.w, l.h, mapped_box(shift, bounds));
        l.bits = bits;
    }
    if (ok && upright) {
        // The first row of samples is at the top of the unit square.
        double ox = l.turned ? m.f : m.e, dx = l.turned ? m.b : m.a;
        double oy = l.turned ? m.e + m.c : m.f + m.d, dy = l.turned ? -m.c : -m.d;
        double x0 = l.turned ? bounds.y0 : bounds.x0, x1 = l.turned ? bounds.y1 : bounds.x1;
        double y0 = l.turned ? bounds.x0 : bounds.y0, y1 = l.turned ? bounds.x1 : bounds.y1;
        int cx = l.turned ? l.top : l.left, cw = l.turned ? l.h : l.w;
        int cy = l.turned ? l.left : l.top, ch = l.turned ? l.w : l.h;
        double px = picture.wide / dx, py = picture.high / dy, qx = mask.wide / dx, qy = mask.high / dy;
        bool rows = picture.jpx;
        ok = axis_load(&l.x, cx, cx + cw, x0, x1, ox - picture.shift / px, px, picture.w, picture.wide, l.smooth,
                       rows) &&
             axis_load(&l.y, cy, cy + ch, y0, y1, oy - picture.shift / py, py, picture.h, picture.high, l.smooth,
                       rows) &&
             (!l.mask ||
              (axis_load(&l.mx, cx, cx + cw, x0, x1, ox - mask.shift / qx, qx, mask.w, mask.wide, false, true) &&
               axis_load(&l.my, cy, cy + ch, y0, y1, oy - mask.shift / qy, qy, mask.h, mask.high, false, true)));
        l.scratch = mem_zero((size_t)threads, sizeof *l.scratch);
        l.sum = mem_zero((size_t)threads, sizeof *l.sum);
        ok = ok && l.scratch && l.sum &&
             (rows ? lay_wavelets(pool, &l, (double[]){x0, x1, y0, y1}) : parallel(pool, ch, lay_row, &l));
        for (int i = 0; i < threads; ++i) {
            if (l.scratch) mem_free(l.scratch[i]);
            if (l.sum) mem_free(l.sum[i]);
        }
        mem_free(l.scratch);
        mem_free(l.sum);
        axis_drop(&l.x);
        axis_drop(&l.y);
        axis_drop(&l.mx);
        axis_drop(&l.my);
    } else if (ok) {
        Box seen = {l.left, l.top, l.left + l.w, l.top + l.h};
        ok = shrink(pool, &picture, m, seen, &l.cells, &l.area, &l.inverse) &&
             (!l.mask || shrink(pool, &mask, m, seen, &l.mask_cells, &l.mask_area, &l.mask_inverse)) &&
             parallel(pool, l.h, lay_points, &l);
        mem_free(l.cells);
        mem_free(l.mask_cells);
    }
    mem_free(bits);
    drop_plane(&picture);
    drop_plane(&mask);
    return ok;
}

// Short names in the colour space of an inline picture.
static bool long_name(Obj v, Buffer *out)
{
    static const char *const names[][2] = {
        {"G", "/DeviceGray"}, {"RGB", "/DeviceRGB"}, {"CMYK", "/DeviceCMYK"}, {"I", "/Indexed"}};
    if (v.kind == NAME)
        for (int i = 0; i < 4; ++i)
            if (name(v, names[i][0]))
                return append(out, names[i][1], strlen(names[i][1]), 1u << 20) && append(out, " ", 1, 1u << 20);
    return append(out, v.raw.data, v.raw.len, 1u << 20) && append(out, " ", 1, 1u << 20);
}

static bool inline_space(File *file, Obj resources, Obj v, Buffer *out)
{
    if (v.kind == NAME && !name(v, "G") && !name(v, "RGB") && !name(v, "CMYK") && !name(v, "DeviceGray") &&
        !name(v, "DeviceRGB") && !name(v, "DeviceCMYK")) {
        v = resource(file, resources, "ColorSpace", v);
        if (v.kind != NAME && v.kind != ARRAY) return false;
    }
    if (v.kind != ARRAY) return long_name(v, out);
    if (!append(out, "[", 1, 1u << 20)) return false;
    Lexer t = elements(v);
    for (int i = 0;; ++i) {
        Obj part = object(&t);
        if (part.kind == END) return append(out, "] ", 2, 1u << 20);
        if (part.kind == INVALID ||
            !(i < 2 ? long_name(part, out)
                    : append(out, part.raw.data, part.raw.len, 1u << 20) && append(out, " ", 1, 1u << 20)))
            return false;
    }
}

// An inline picture with filters, short names or another colour space becomes
// plain gray, RGB or stencil samples while the page is read. The lexer starts
// after BI and ends after EI. Without a filter the size tells where the data
// end, else the first EI does whose data can be decoded to the full size.
Samples *inline_picture(File *file, Arena *arena, Lexer *s, Obj resources)
{
    Buffer text = {0};
    Samples *out = NULL;
    Plane p = {0};
    bool ok = file && append(&text, "<<", 2, 1u << 20), filtered = false;
    for (int i = 0; ok; ++i) {
        Obj k = token(s);
        if (word(k, "ID")) break;
        Obj v = k.kind == NAME && i < 16 ? object(s) : (Obj){0};
        ok = v.kind > INVALID && v.kind != REF && append(&text, k.raw.data, k.raw.len, 1u << 20) &&
             append(&text, " ", 1, 1u << 20) &&
             (name(k, "ColorSpace") || name(k, "CS")
                  ? inline_space(file, resources, v, &text)
                  : append(&text, v.raw.data, v.raw.len, 1u << 20) && append(&text, " ", 1, 1u << 20));
        filtered |= (name(k, "Filter") || name(k, "F")) && !(v.kind == ARRAY && !item(v, 0).kind);
    }
    ok = ok && append(&text, ">>", 2, 1u << 20) && s->p < s->end && white(*s->p);
    if (ok) {
        if (*s->p++ == '\r' && s->p < s->end && *s->p == '\n') ++s->p;
        const Byte *start = s->p;
        Lexer t = lexer(bytes(&text));
        Source source = {.file = file, .dict = object(&t), .brief = true};
        ok = source.dict.kind == DICT;
        if (ok && !filtered) {
            source.raw = (Bytes){start, (size_t)(s->end - start)};
            ok = load_plane(&p, &source, false, 1e9, 1e9, (Color){0});
            if (ok) s->p = start + p.taken;
            ok = ok && word(token(s), "EI");
        } else if (ok) {
            ok = false;
            int tries = 0;
            for (const Byte *q = start; !ok && tries < 64 && q < s->end && (q = memchr(q, 'E', (size_t)(s->end - q)));
                 ++q) {
                // Some writers leave out the white space in front of it.
                if (s->end - q < 2 || q[1] != 'I' || (s->end - q > 2 && !white(q[2])) || q == start) continue;
                ++tries;
                const Byte *end = q;
                if (white(end[-1])) --end;
                if (end > start && end[-1] == '\r' && *end == '\n') --end;
                source.raw = (Bytes){start, (size_t)(end - start)};
                ok = load_plane(&p, &source, false, 1e9, 1e9, (Color){0});
                if (ok) s->p = q + 2;
                else {
                    drop_plane(&p);
                    p = (Plane){0};
                }
            }
        }
    }
    if (ok) {
        size_t stride = p.stencil ? p.stride : 3 * (size_t)p.w, size = stride * p.h;
        out = take(arena, 1, sizeof *out);
        Byte *data = size <= (128u << 20) ? take(arena, size, 1) : NULL;
        Byte *line = mem_new((size_t)p.w, 4);
        ok = out && data && line;
        if (ok) {
            *out = (Samples){.raw = {data, size},
                             .stride = stride,
                             .w = p.w,
                             .h = p.h,
                             .n = p.stencil ? 1 : 3,
                             .bits = p.stencil ? 1 : 8,
                             .stencil = p.stencil,
                             .decode = {0, 1, 0, 1, 0, 1}};
            if (p.stencil) {
                out->decode[0] = p.decode[0];
                out->decode[1] = p.decode[1];
                memcpy(data, p.data, size);
            } else
                for (int y = 0; y < p.h; ++y) {
                    sample_row(&p, y, 0, p.w, line);
                    for (int x = 0; x < p.w; ++x)
                        memcpy(data + (size_t)y * stride + 3 * (size_t)x, line + 4 * (size_t)x, 3);
                }
        }
        mem_free(line);
    }
    drop_plane(&p);
    discard(&text);
    return ok ? out : NULL;
}

// ---- Files that cannot be opened as they are ---------------------------
//
// A file with a damaged cross-reference, or one that is encrypted with an
// empty password so that anybody may read it, is written again in memory: the
// last object of each number that a scan finds, with the true length of its
// stream, decrypted, under one new table. The ordinary reader opens the copy.
// Object streams are copied like others: the table names the places in them.

typedef struct {
    int id, generation;
    size_t order;  // place in the file
    Obj value;
    Bytes stream;
    bool data, crate;    // has a stream, with objects in it
    bool linked, exact;  // its length is an object of its own, is right in the dictionary
} Found;

// An object stream with the objects in it. Pages have no length.
typedef struct {
    int id;
    uint32_t crate, index, at, len;
} Packed;
typedef struct {
    size_t stream, count, first;
    Buffer text;
    Packed *v;
    size_t n;
    bool done;
} Crate;

// A word of the file, the next one for every place between "from" and "at".
typedef struct {
    const Byte *from, *at;
} Ahead;

typedef struct {
    size_t order;
    Obj dict;
} Trailer;
typedef struct Scan {
    const Byte *at;  // where it goes on
    Found *v;
    size_t n, cap;
    Trailer trailer[64];
    int trailers;
    Buffer *unpacked;  // texts of mended objects
    size_t streams, spare;
    Buffer mended;
    Ahead stream_end, object_end;
    size_t wasted;      // bytes read for values that are none
    size_t passed;      // bytes of streams, which nobody looks at
    struct Scan *part;  // of other threads
    int parts;
    Crate *crate;
    size_t crates;
    Packed *packed;
    size_t inside;
    int *last, top;  // index by number; the packed ones come after the others
} Scan;

enum {
    MAX_OBJECTS = 1 << 21,
    MAX_NUMBER = 1 << 23,
    MAX_COPY = 768 << 20,
    MAX_WASTE = 256 << 20,
    HOPELESS = 1 << 30,
    MAX_TEXTS = 256 << 20
};

static const Found *holder(const Scan *s, const Packed *p) { return s->v + s->crate[p->crate].stream; }

// Packed objects have the place of their container.
static size_t order_of(const Scan *s, size_t i)
{ return i < s->n ? s->v[i].order : holder(s, s->packed + (i - s->n))->order; }

// The last object of each number.
static bool index_objects(Scan *s)
{
    int top = 0;
    size_t n = s->n + s->inside;
    for (size_t i = 0; i < n; ++i) {
        int id = i < s->n ? s->v[i].id : s->packed[i - s->n].id;
        if (id > top) top = id;
    }
    int *last = mem_resize(s->last, (size_t)top + 1, sizeof *last);
    if (!last) return false;
    s->last = last;
    s->top = top;
    for (int i = 0; i <= top; ++i) last[i] = -1;
    for (size_t i = 0; i < n; ++i) {
        int *j = last + (i < s->n ? s->v[i].id : s->packed[i - s->n].id);
        if (*j < 0 || order_of(s, i) >= order_of(s, (size_t)*j)) *j = (int)i;
    }
    return true;
}

static const Found *found(const Scan *s, int id)
{ return id >= 0 && id <= s->top && s->last[id] >= 0 && (size_t)s->last[id] < s->n ? s->v + s->last[id] : NULL; }

static const Packed *inside(const Scan *s, int id)
{
    return id >= 0 && id <= s->top && s->last[id] >= 0 && (size_t)s->last[id] >= s->n
               ? s->packed + ((size_t)s->last[id] - s->n)
               : NULL;
}

static Obj found_object(const Scan *s, Obj v)
{
    static const Byte page[] = "<</Type/Page>>";
    for (int i = 0; v.kind == REF && i < 8; ++i) {
        const Found *f = found(s, v.id);
        const Packed *p = inside(s, v.id);
        v = f ? f->value : (Obj){0};
        const Byte *text = p && p->len ? s->crate[p->crate].text.data + p->at : page;
        if (p) v = object(&(Lexer){text, p->len ? text + p->len : page + sizeof page - 1});
    }
    return v.kind == REF ? (Obj){0} : v;
}

static bool keep(Scan *s, const Found *f, size_t n)
{
    if (n > MAX_OBJECTS - s->n) return false;
    if (s->n + n > s->cap) {
        size_t cap = s->cap ? 2 * s->cap : 1024;
        while (cap < s->n + n) cap *= 2;
        Found *v = mem_resize(s->v, cap, sizeof *v);
        if (!v) return false;
        s->v = v;
        s->cap = cap;
    }
    memcpy(s->v + s->n, f, n * sizeof *f);
    s->n += n;
    return true;
}

static void keep_trailer(Scan *s, Trailer t)
{
    if (s->trailers == 64) memmove(s->trailer, s->trailer + 1, --s->trailers * sizeof t);
    s->trailer[s->trailers++] = t;
}

// The data end where the dictionary says if the keyword is there, else at the
// next keyword without the line end before it.
static bool stream_end(const Byte *p, size_t length, const Byte *end)
{
    if (length > (size_t)(end - p)) return false;
    p += length;
    for (int i = 0; i < 4 && p < end && white(*p); ++i) ++p;
    return end - p >= 9 && !memcmp(p, "endstream", 9);
}

static const Byte *ahead(Ahead *a, const Byte *p, const Byte *end, const char *word)
{
    if (!a->from || p < a->from || p > a->at) {
        const Byte *q = find(p, end, word);
        *a = (Ahead){p, q ? q : end};
    }
    return a->at == end ? NULL : a->at;
}

static const Byte *next_end(Scan *s, const Byte *p, const Byte *end)
{
    const Byte *q = ahead(&s->stream_end, p, end, "endstream"), *o = ahead(&s->object_end, p, end, "endobj");
    if (o && (!q || o < q)) q = o;
    else if (o) {
        // The data can hold the word as well. Then the one just before "endobj"
        // counts, unless another object begins on the way.
        while (o > q && white(o[-1])) --o;
        if (o - q > 9 && !memcmp(o - 9, "endstream", 9) && !find(q + 9, o - 9, "obj")) q = o - 9;
    }
    if (!q) return end;
    if (q > p && q[-1] == '\n') --q;
    if (q > p && q[-1] == '\r') --q;
    return q;
}

static Buffer *new_text(Scan *s)
{
    if (s->streams == s->spare) {
        size_t spare = s->spare ? 2 * s->spare : 64;
        Buffer *b = mem_resize(s->unpacked, spare, sizeof *b);
        if (!b) return NULL;
        s->unpacked = b;
        s->spare = spare;
    }
    s->unpacked[s->streams] = (Buffer){0};
    return s->unpacked + s->streams++;
}

// A dictionary starts here, also if its second bracket is damaged.
static bool opens_pairs(const Lexer *t)
{
    if (t->end - t->p < 2 || *t->p != '<') return false;
    Byte c = t->p[1], small = c | 32;
    return !white(c) && c != '>' && !digit(c) && (small < 'a' || small > 'f');
}

// Values that never end are not looked through again and again.
static const Byte *readable_end(const Scan *s, const Byte *from, const Byte *end)
{ return s->wasted > MAX_WASTE && end - from > 4096 ? from + 4096 : end; }

// Damage in a dictionary or an array costs only the entry that it hits. This
// writes the rest anew, to the closing bracket or to a word that cannot stand
// inside of it.
static bool mend(Scan *s, Lexer *t, bool dict, int depth)
{
    Buffer *out = &s->mended;
    bool key = dict;  // a key comes next
    bool ok = depth < 64 && append(out, dict ? "<<" : "[", dict ? 2 : 1, MAX_COPY);
    while (ok && s->wasted <= HOPELESS) {
        spaces(t);
        const Byte *from = t->p;
        if (from == t->end) break;
        if (*from == ']' || (*from == '>' && t->end - from > 1 && from[1] == '>')) {
            bool own = dict == (*from == '>');
            if (own || !depth) t->p += *from == '>' ? 2 : 1;
            if (own || depth) break;
            continue;
        }
        size_t before = out->len;
        bool pairs = opens_pairs(t), inner = pairs || *from == '[';
        Lexer in = {from, readable_end(s, from, t->end)};
        Obj v = inner ? (Obj){.kind = pairs ? DICT : ARRAY} : object(&in);
        if (word(v, "stream") || word(v, "obj") || word(v, "endobj")) break;
        if (*from == '(' || *from == '<') s->wasted += v.kind == INVALID ? (size_t)(in.p - from) : 0;
        if (inner) {
            t->p += pairs ? 2 : 1;
            ok = mend(s, t, pairs, depth + 1);
        } else if (v.kind > INVALID && v.kind != PROC && v.kind != RPROC &&
                   (v.kind != KEYWORD || word(v, "true") || word(v, "false") || word(v, "null"))) {
            t->p = v.raw.data + v.raw.len;
            ok = append(out, v.raw.data, v.raw.len, MAX_COPY);
        } else {
            // A number may have something behind it.
            const Byte *p = from;
            while (p < t->end && (digit(*p) || *p == '-' || *p == '.')) ++p;
            Obj n = token(&(Lexer){from, p});
            if (n.kind == NUMBER) ok = append(out, from, (size_t)(p - from), MAX_COPY);
            p += p == from;
            while (p < t->end && !delim(*p)) ++p;
            t->p = p;
            if (n.kind != NUMBER) continue;
        }
        if (key && v.kind != NAME) out->len = before;
        else {
            ok = ok && append(out, " ", 1, MAX_COPY);
            key = dict && !key;
        }
    }
    if (dict && !key) ok = ok && append(out, "null", 4, MAX_COPY);
    return ok && append(out, dict ? ">>" : "]", dict ? 2 : 1, MAX_COPY);
}

static Obj mended(Scan *s, Lexer *t, const Byte *from, const Byte *end)
{
    const Byte *to = ahead(&s->object_end, from, end, "endobj");
    Lexer in = {from, to && to < t->end ? to : t->end};
    spaces(&in);
    bool dict = opens_pairs(&in);
    if (!dict && (in.p == in.end || *in.p != '[')) return (Obj){.kind = INVALID};
    in.p += dict ? 2 : 1;
    Buffer *b = &s->mended, *text;
    b->len = 0;
    if (!mend(s, &in, dict, 0) || !(text = new_text(s)) || !(text->data = mem_resize(NULL, b->len, 1)))
        return (Obj){.kind = INVALID};
    memcpy(text->data, b->data, b->len);
    t->p = in.p;
    return object(&(Lexer){text->data, text->data + b->len});
}

// 12 0 obj. Returns the place after it, or NULL.
static const Byte *object_head(const Byte *p, const Byte *end, int *id, int *generation)
{
    int64_t v[2];
    for (int i = 0; i < 2; ++i) {
        const Byte *a = p;
        for (v[i] = 0; p < end && digit(*p) && p - a < 10; ++p) v[i] = 10 * v[i] + *p - '0';
        const Byte *b = p;
        for (bool note = false; p < end && p - b < 256; ++p) {
            if (*p == '%') note = true;
            else if (*p == '\n' || *p == '\r') note = false;
            else if (!note && !white(*p)) break;
        }
        if (b == a || (p == b && !i)) return NULL;
    }
    if (end - p < 3 || memcmp(p, "obj", 3) || v[0] < 1 || v[0] >= MAX_NUMBER || v[1] > 65535) return NULL;
    *id = (int)v[0];
    *generation = (int)v[1];
    return p + 3;
}

// The next "obj" or "trailer" from p on, or the end. A mark in front of a word that only begins like the
// latter does no harm.
static const Byte *next_mark(const Byte *p, const Byte *end)
{
    typedef Byte Row __attribute__((vector_size(32)));
    typedef uint64_t Test __attribute__((vector_size(32)));
    for (; end - p >= 34; p += 32) {
        Row a, b, c;
        memcpy(&a, p, sizeof a);
        memcpy(&b, p + 1, sizeof b);
        memcpy(&c, p + 2, sizeof c);
        const Test hit = (Test)(((a == 'o') & (b == 'b') & (c == 'j')) | ((a == 't') & (b == 'r') & (c == 'a')));
        if (hit[0] | hit[1] | hit[2] | hit[3]) break;
    }
    for (; end - p >= 3; ++p)
        if (!memcmp(p, "obj", 3) || !memcmp(p, "tra", 3)) return p;
    return end;
}

// The end of a dictionary or an array, quicker than object() finds it. NULL if there is anything in it that
// object() has to judge, or a number that is none at "odd". A name that can be the type of the reader's own
// streams is told.
static const Byte *usual_end(const Byte *p, const Byte *end, bool *own, const Byte **odd)
{
    enum { DEEP = 48, LONG = 64 };
    bool dict[DEEP];
    int depth = 0;
    while (p < end) {
        const Byte *a = p;
        const Byte c = *p++;
        if (white(c)) continue;
        if (c == '/') {
            while (p < end && !delim(*p)) ++p;
            if (p - a > 4096) return NULL;
            if ((p - a == 5 && !memcmp(a, "/XRef", 5)) || (p - a == 7 && !memcmp(a, "/ObjStm", 7)) ||
                (p - a > 5 && memchr(a, '#', (size_t)(p - a))))
                *own = true;
        } else if (digit(c) || c == '-' || c == '.' || c == '+') {
            int digits = digit(c), points = c == '.';
            for (; p < end && !delim(*p); ++p) {
                if (digit(*p)) ++digits;
                else if (*p != '.' || ++points > 1) {
                    *odd = p;
                    return NULL;
                }
            }
            if (!digits || points > 1 || p - a > LONG) return NULL;
        } else if (c == '<' || c == '[') {
            const bool pairs = c == '<' && p < end && *p == '<';
            if (c == '<' && !pairs) {
                p = memchr(p, '>', (size_t)(end - p));
                if (!p) return NULL;
                ++p;
                continue;
            }
            p += pairs;
            if (depth == DEEP) return NULL;
            dict[depth++] = pairs;
        } else if (c == '>' || c == ']') {
            const bool pairs = c == '>';
            if (pairs && (p == end || *p++ != '>')) return NULL;
            if (dict[--depth] != pairs) return NULL;
            if (!depth) return p;
        } else if (c == '(') {
            for (int open = 1; open;) {
                if (p == end) return NULL;
                const Byte ch = *p++;
                if (ch == '\\') p += p < end;
                else if (ch == '(' && ++open > 200) return NULL;
                else if (ch == ')') --open;
            }
        } else if (c == ')' || c == '%' || c == '{' || c == '}') return NULL;
        else {
            while (p < end && !delim(*p)) ++p;
            if (p - a > 4096) return NULL;
        }
    }
    return NULL;
}

static Obj found_value(Lexer *t, bool *own)
{
    spaces(t);
    if (t->end - t->p > 1 && (*t->p == '[' || (*t->p == '<' && t->p[1] == '<'))) {
        const Byte *from = t->p, *odd = NULL, *to = usual_end(from, t->end, own, &odd);
        if (to || odd) t->p = to ? to : odd;
        if (to) return (Obj){.raw = {from, (size_t)(to - from)}, .kind = *from == '[' ? ARRAY : DICT};
        if (odd) return (Obj){.kind = INVALID};
    }
    *own = true;
    return object(t);
}

// Go on to the first place from stop on where an object can begin. Another scan may have been here before.
// It did not know whether it began in the middle of something, but where both begin with an object at the
// same place they go on alike, and the rest is taken from there. Leave it to the next call to go on when
// more than "most" bytes were wasted.
static bool scan_to(Scan *s, Bytes in, const Byte *stop, const Scan *other, size_t most)
{
    enum { HEAD = 2 * (10 + 256) };  // of an object at most, see above
    const Byte *p = s->at, *end = in.data + in.len, *mark = NULL;
    size_t next = 0;
    while (p < stop && s->wasted <= most) {
        if (s->wasted > HOPELESS) {
            p = end;
            break;
        }  // make do with what there is so far
        if (!mark || p > mark) mark = next_mark(p, end);
        if (mark - p > HEAD) {
            // Nothing begins before.
            p = mark == end || stop - p < mark - p - HEAD ? stop : mark - HEAD;
            continue;
        }
        if (*p == 't' && end - p > 7 && !memcmp(p, "trailer", 7)) {
            Lexer t = lexer((Bytes){p + 7, (size_t)(end - p - 7)});
            size_t order = (size_t)(p - in.data);
            Obj v = object(&t);
            p += 7;
            if (v.kind != DICT) continue;
            keep_trailer(s, (Trailer){order, v});
            p = t.p;
            continue;
        }
        Found f = {.order = (size_t)(p - in.data)};
        const Byte *q = !digit(*p) || (p > in.data && (digit(p[-1]) || p[-1] == '.' || p[-1] == '-'))
                            ? NULL
                            : object_head(p, end, &f.id, &f.generation);
        if (!q) {
            ++p;
            continue;
        }
        while (other && next < other->n && other->v[next].order < f.order) ++next;
        if (other && next < other->n && other->v[next].order == f.order) {
            for (int i = 0; i < other->trailers; ++i)
                if (other->trailer[i].order > f.order) keep_trailer(s, other->trailer[i]);
            s->wasted += other->wasted;
            s->at = other->at;
            return keep(s, other->v + next, other->n - next);
        }
        Lexer t = {q, readable_end(s, q, end)};
        bool own = false;  // can be a cross-reference or a stream of objects
        f.value = found_value(&t, &own);
        if (f.value.kind <= INVALID) {
            s->wasted += (size_t)(t.p - q);
            f.value = mended(s, &t, q, end);
            own = true;
        }
        t.end = end;
        if (f.value.kind <= INVALID || f.value.kind > KEYWORD || word(f.value, "endobj")) {
            p = q;
            continue;
        }
        p = t.p;
        const Obj type = own ? field(f.value, "Type") : (Obj){0};
        if (f.value.kind == DICT) {
            Lexer u = t;
            if (word(token(&u), "stream")) {
                q = u.p;
                while (q < end && *q == ' ') ++q;
                if (q < end && *q == '\r') ++q;
                if (q < end && *q == '\n') ++q;
                size_t length;
                f.data = true;
                f.crate = name(type, "ObjStm");
                const Obj told = field(f.value, "Length");
                bool known = natural(told, in.len, &length);
                f.linked = told.kind == REF;
                f.exact = known && stream_end(q, length, end);
                if (!f.exact) {
                    size_t to = (size_t)(next_end(s, q, end) - q);
                    // If its keyword is damaged as well the length can be right.
                    if (!known || length > to || to - length > 32 || stream_end(q, to, end)) length = to;
                }
                f.stream = (Bytes){q, length};
                s->passed += length;
                p = q + length;
            }
        }
        // Its dictionary says what the trailer says, even if its data are cut off.
        if (name(type, "XRef")) keep_trailer(s, (Trailer){f.order, f.value});
        else if (!keep(s, &f, 1)) return false;
    }
    s->at = p;
    return true;
}

typedef struct {
    Bytes in;
    const Byte *from;
    size_t step;
    Scan *part;
    int parts;
} Search;
static bool search(void *context, int task, int slot)
{
    (void)slot;
    const Search *a = context;
    Scan *s = a->part + task;
    s->at = a->from + (size_t)task * a->step;
    const Byte *stop = task + 1 < a->parts ? s->at + a->step : a->in.data + a->in.len;
    // What there is of a scan that failed is right as well.
    (void)scan_to(s, a->in, stop, NULL, (size_t)MAX_WASTE / (size_t)a->parts);
    return true;
}

// All of the file, the rest of it by all threads once there is much to read. That does not pay where most
// bytes belong to streams, which this thread passes over and the others would have to look at.
static bool scan_file(Scan *s, Bytes in, Pool *pool)
{
    enum { PIECE = 1 << 17 };
    const Byte *end = in.data + in.len;
    bool ok = true;
    s->at = in.data;
    while (ok && s->at < end) {
        size_t done = (size_t)(s->at - in.data), rest = in.len - done, looked = done - s->passed;
        if (s->part || pool_threads(pool) < 2 || rest < 4 * PIECE || looked < PIECE / 2 || looked < done / 16) {
            ok = scan_to(s, in, rest > PIECE ? s->at + PIECE : end, NULL, SIZE_MAX);
            continue;
        }
        Search all = {.in = in, .from = s->at};
        all.parts = (int)fmin((double)(rest / PIECE), 4 * pool_threads(pool));
        all.step = rest / (size_t)all.parts;
        all.part = s->part = mem_zero((size_t)all.parts, sizeof *s->part);
        if (!all.part) return false;
        s->parts = all.parts;
        ok = parallel(pool, all.parts, search, &all);
        for (int i = 0; ok && i < all.parts; ++i) {
            const Byte *stop = i + 1 < all.parts ? all.from + (size_t)(i + 1) * all.step : end;
            if (s->at < stop) ok = scan_to(s, in, stop, all.part + i, SIZE_MAX);
            if (ok && s->at < stop) ok = scan_to(s, in, stop, NULL, SIZE_MAX);
        }
    }
    // A length can be an object of its own, which is known only now.
    if (!ok || !s->n || !index_objects(s)) return false;
    for (size_t i = 0; i < s->n; ++i) {
        size_t length;
        if (!s->v[i].linked) continue;
        const Byte *q = s->v[i].stream.data;
        if (natural(found_object(s, field(s->v[i].value, "Length")), in.len, &length) && length > s->v[i].stream.len &&
            stream_end(q, length, end))
            s->v[i].stream.len = length;
    }
    return true;
}

static void scan_drop(Scan *s)
{
    for (int i = 0; i < s->parts; ++i) scan_drop(s->part + i);
    for (size_t i = 0; i < s->streams; ++i) discard(s->unpacked + i);
    for (size_t i = 0; i < s->crates; ++i) {
        discard(&s->crate[i].text);
        mem_free(s->crate[i].v);
    }
    mem_free(s->part);
    mem_free(s->unpacked);
    discard(&s->mended);
    mem_free(s->crate);
    mem_free(s->packed);
    mem_free(s->v);
    mem_free(s->last);
}

static Obj seen(void *scan, Obj v) { return found_object(scan, v); }

static bool print(Buffer *out, const char *text) { return append(out, text, strlen(text), MAX_COPY); }

// A page, and surely no node of the tree?
static bool leaf_page(Bytes v)
{
    bool page = false;
    for (const Byte *p = v.data, *end = p + v.len; (p = memchr(p, '/', (size_t)(end - p))); ++p) {
        if (end - p < 6) break;
        if (!memcmp(p, "/Kids", 5)) return false;
        if (memcmp(p, "/Type", 5)) continue;
        Lexer t = {p + 5, end};
        spaces(&t);
        page |= end - t.p > 5 && !memcmp(t.p, "/Page", 5) && delim(t.p[5]);
    }
    return page && v.len > 4 && v.data[0] == '<' && v.data[1] == '<' && v.data[v.len - 1] == '>' &&
           v.data[v.len - 2] == '>';
}

// Read an object stream, which is packed by Flate or not at all, and note the objects inside.
static bool open_crate(const Scan *s, Crate *b, const Lock *lock, size_t limit, Pool *pool)
{
    const Found *c = s->v + b->stream;
    Obj filter = found_object(s, field(c->value, "Filter")), params = found_object(s, field(c->value, "DecodeParms"));
    if (filter.kind == ARRAY && !item(filter, 1).kind) filter = found_object(s, item(filter, 0));
    if (params.kind == DICT && found_object(s, field(params, "Predictor")).num > 1) return false;
    Buffer clear = {0};
    Bytes raw = c->stream;
    bool ok = !lock || lock_undo(lock, lock->streams, c->id, c->generation, raw, &clear, MAX_COPY);
    if (lock) raw = bytes(&clear);
    if (ok && name(filter, "FlateDecode")) ok = flate(raw, &b->text, limit, pool);
    else ok = ok && !filter.kind && append(&b->text, raw.data, raw.len, limit);
    discard(&clear);
    const Bytes text = bytes(&b->text);
    // Its objects are lost if a container is damaged. Leave that to others.
    if (!ok || b->first > text.len) return false;
    size_t count = b->count, n = 0;
    if (count > b->first / 3 + 1) count = b->first / 3 + 1;  // no number takes less room
    uint32_t *head = mem_new(2 * count + 1, sizeof *head);
    b->v = mem_new(count + 1, sizeof *b->v);
    if (!head || !b->v) {
        mem_free(head);
        return false;
    }
    Lexer t = lexer((Bytes){text.data, b->first});
    for (size_t id, at;
         n < count && natural(token(&t), MAX_NUMBER - 1, &id) && natural(token(&t), text.len - b->first, &at); ++n) {
        head[2 * n] = (uint32_t)id;
        head[2 * n + 1] = (uint32_t)(b->first + at);
    }
    b->n = 0;
    for (size_t j = 0; j < n; ++j) {
        const Byte *from = text.data + head[2 * j + 1], *end = text.data + text.len;
        const Byte *to = j + 1 < n && head[2 * j + 3] > head[2 * j + 1] ? text.data + head[2 * j + 3] : end;
        while (from < to && white(*from)) ++from;
        while (to > from && white(to[-1])) --to;
        Bytes v = {from, (size_t)(to - from)};
        bool page = leaf_page(v);
        if (!page && !(v.len > 4 && from[0] == '<' && from[1] == '<' && to[-1] == '>' && to[-2] == '>')) {
            Obj value = object(&(Lexer){from, end});
            if (value.kind <= INVALID || value.kind > KEYWORD) continue;
            v = value.raw;
        }
        if (head[2 * j])
            b->v[b->n++] = (Packed){(int)head[2 * j], (uint32_t)(b - s->crate), (uint32_t)j,
                                    (uint32_t)(v.data - text.data), page ? 0 : (uint32_t)v.len};
    }
    mem_free(head);
    return true;
}

// Small ones are opened side by side. Large ones have all threads for themselves, and the memory that they
// may take depends on the others.
enum { SMALL_CRATE = 1 << 18, SMALL_TEXT = 8 << 20 };
typedef struct {
    Scan *s;
    const Lock *lock;
} Opening;
static bool open_small(void *context, int task, int slot)
{
    (void)slot;
    const Opening *o = context;
    Crate *b = o->s->crate + task;
    if (o->s->v[b->stream].stream.len > SMALL_CRATE) return true;
    b->done = open_crate(o->s, b, o->lock, SMALL_TEXT, NULL);
    return true;
}

static bool unpack_objects(Scan *s, const Lock *lock, Pool *pool)
{
    size_t room = 0, packed = 0, total = 0;
    for (size_t i = 0; i < s->n; ++i) {
        const Found *c = s->v + i;
        Crate b = {.stream = i};
        if (!c->crate || !natural(found_object(s, field(c->value, "N")), MAX_OBJECTS, &b.count) ||
            !natural(found_object(s, field(c->value, "First")), MAX_COPY, &b.first))
            continue;
        if (s->crates == room) {
            room = room ? 2 * room : 64;
            Crate *more = mem_resize(s->crate, room, sizeof *more);
            if (!more) return false;
            s->crate = more;
        }
        s->crate[s->crates++] = b;
        packed += c->stream.len;
    }
    Opening all = {s, lock};
    if (s->crates > 1 && s->crates < INT_MAX && packed > (32u << 10) &&
        !parallel(pool, (int)s->crates, open_small, &all))
        return false;
    for (size_t i = 0; i < s->crates; ++i) {
        Crate *b = s->crate + i;
        if (!b->done) {
            discard(&b->text);
            mem_free(b->v);
            b->v = NULL;
            if (!open_crate(s, b, lock, MAX_TEXTS - total, pool)) return false;
        }
        total += b->text.len;
        s->inside += b->n;
        if (total > MAX_TEXTS || s->n + s->inside > MAX_OBJECTS) return false;
    }
    if (!s->inside) return true;
    if (!(s->packed = mem_new(s->inside, sizeof *s->packed))) return false;
    size_t n = 0;
    for (size_t i = 0; i < s->crates; ++i) {
        const Crate *b = s->crate + i;
        if (b->n) memcpy(s->packed + n, b->v, b->n * sizeof *b->v);
        n += b->n;
    }
    return true;
}

// The leaves of the page tree. A tree that does not hold what it says is not for us.
static int count_pages(const Scan *s, Obj node, int depth, int *budget)
{
    const Packed *page = node.kind == REF ? inside(s, node.id) : NULL;
    if (page && !page->len && depth <= 32) return --*budget < 0 ? -1 : 1;
    node = found_object(s, node);
    if (node.kind != DICT || depth > 32 || --*budget < 0) return -1;
    Obj kids = field(node, "Kids"), count = found_object(s, field(node, "Count"));
    if (!kids.kind) return name(field(node, "Type"), "Page") ? 1 : -1;
    kids = found_object(s, kids);
    if (kids.kind != ARRAY) return -1;
    int sum = 0;
    Lexer t = elements(kids);
    for (Obj kid; (kid = object(&t)).kind != END;) {
        int n = kid.kind == REF ? count_pages(s, kid, depth + 1, budget) : -1;
        if (n < 0) return -1;
        sum += n;
    }
    return count.kind == NUMBER && count.num == sum ? sum : -1;
}

typedef struct {
    const Scan *s;
    const Lock *lock;
    int *number;      // of the object streams in the copy
    const Byte *end;  // of the damaged file
    Anew *to;
} Copy;

static bool write_value(Copy *c, Obj v, const Found *f)
{
    return c->lock && f ? lock_value(c->lock, f->id, f->generation, v, &c->to->text, MAX_COPY)
                        : append(&c->to->text, v.raw.data, v.raw.len, MAX_COPY);
}

// Data that stay with the copy. Readers may look at some bytes behind them.
static bool own_data(Anew *to, Buffer *b)
{
    static const Byte behind[64] = "\nendstream\nendobj\n";
    const size_t len = b->len;
    if (!append(b, behind, sizeof behind, MAX_COPY + sizeof behind)) return false;
    b->len = len;
    if (to->owned == to->room) {
        size_t room = to->room ? 2 * to->room : 16;
        Buffer *more = mem_resize(to->own, room, sizeof *more);
        if (!more) return false;
        to->own = more;
        to->room = room;
    }
    to->own[to->owned++] = *b;
    *b = (Buffer){0};
    return true;
}

// 12 0 obj
static bool write_head(Copy *c, int number, int generation)
{
    char line[32], *p = line + sizeof line;
    memcpy(p -= 5, " obj\n", 5);
    do *--p = (char)('0' + generation % 10);
    while (generation /= 10);
    *--p = ' ';
    do *--p = (char)('0' + number % 10);
    while (number /= 10);
    return append(&c->to->text, p, (size_t)(line + sizeof line - p), MAX_COPY);
}

static bool write_extent(Copy *c, Extent e)
{
    Anew *to = c->to;
    if (to->extents == to->places) {
        size_t places = to->places ? 2 * to->places : 256;
        Extent *more = mem_resize(to->extent, places, sizeof *more);
        if (!more) return false;
        to->extent = more;
        to->places = places;
    }
    const uint32_t which = (uint32_t)to->extents;
    to->extent[to->extents++] = e;
    return print(&to->text, "stream\n") && append(&to->text, &which, sizeof which, MAX_COPY) &&
           print(&to->text, "\nendobj\n");
}

// An object with its stream.
static bool write_stream(Copy *c, int number, const Found *f)
{
    Buffer *out = &c->to->text;
    Extent e = {.data = f->stream};
    char line[40] = "\n";
    bool ok = write_head(c, number, f->generation) && (f->exact ? write_value(c, f->value, f) : print(out, "<<"));
    Lexer t = f->exact ? (Lexer){0} : elements(f->value);
    for (Obj key; ok && (key = object(&t)).kind == NAME;) {
        Obj v = object(&t);
        if (v.kind <= INVALID) break;
        if (name(key, "Length")) continue;
        ok = append(out, key.raw.data, key.raw.len, MAX_COPY) && print(out, " ") && write_value(c, v, f) &&
             print(out, " ");
    }
    if (c->end - (e.data.data + e.data.len) < 64) {
        Buffer b = {0};
        ok = ok && append(&b, e.data.data, e.data.len, MAX_COPY) && own_data(c->to, &b);
        if (ok) e.data = bytes(c->to->own + c->to->owned - 1);
        discard(&b);
    }
    if (!f->exact) snprintf(line, sizeof line, "/Length %zu>>\n", e.data.len);
    return ok && print(out, line) && write_extent(c, e);
}

// An object stream as it was unpacked, under a number of its own.
static bool write_crate(Copy *c, int number, Crate *b)
{
    char line[128];
    const size_t len = b->text.len;
    if (!own_data(c->to, &b->text)) return false;
    snprintf(line, sizeof line, "%d %d obj\n<</Type/ObjStm/N %zu/First %zu/Length %zu>>\n", number,
             c->s->v[b->stream].generation, b->count, b->first, len);
    return print(&c->to->text, line) && write_extent(c, (Extent){bytes(c->to->own + c->to->owned - 1), true});
}

// One row of the new table: the kind, eight digits, and three more bytes.
static bool write_row(Buffer *out, int kind, size_t where, int which)
{
    return append(out,
                  (Byte[]){(Byte)kind, (Byte)(where >> 24), (Byte)(where >> 16), (Byte)(where >> 8), (Byte)where,
                           (Byte)(which >> 16), (Byte)(which >> 8), (Byte)which},
                  8, MAX_COPY);
}

// The last catalog is the root of a file without a trailer.
static Obj last_catalog(const Scan *s)
{
    int best = 0;
    for (int i = 1; i <= s->top; ++i) {
        const Packed *p = inside(s, i);
        Obj v = s->last[i] < 0 || (p && !p->len) ? (Obj){0} : found_object(s, (Obj){.kind = REF, .id = i});
        if (v.kind == DICT && name(field(v, "Type"), "Catalog") &&
            (!best || order_of(s, (size_t)s->last[i]) > order_of(s, (size_t)s->last[best])))
            best = i;
    }
    return best ? (Obj){.kind = REF, .id = best} : (Obj){0};
}

static bool write_copy(Copy *c, Obj root, Obj catalog)
{
    const Scan *s = c->s;
    Buffer *out = &c->to->text;
    int size = s->top + 1;
    size_t *at = mem_zero((size_t)s->top + 1, sizeof *at), *place = mem_zero(s->crates + 1, sizeof *place);
    bool ok = at && place;
    // The reader asks for the type of the catalog.
    const bool bare = !field(catalog, "Type").kind;
    char line[128];
    size_t need = out->len + 65536;
    for (size_t i = 0; i < s->n; ++i) need += s->v[i].value.raw.len + 48;
    if (ok) (void)reserve(out, need, MAX_COPY);  // about as much as it takes, at once
    for (int i = 0; ok && i <= s->top; ++i) {
        const Found *f = found(s, i);
        const Packed *p = inside(s, i);
        if (p && !(bare && i == root.id)) {
            c->number[p->crate] = -1;
            continue;
        }
        if (!p && (!f || f->crate)) continue;
        at[i] = out->len;
        if (f && f->data) {
            ok = write_stream(c, i, f);
            continue;
        }
        ok = write_head(c, i, f ? f->generation : 0);
        Obj v = f ? f->value : catalog;
        if (bare && i == root.id) {
            ok = ok && print(out, "<</Type/Catalog ");
            v.raw.data += 2;
            v.raw.len -= 2;
        }
        ok = ok && write_value(c, v, f) && print(out, "\nendobj\n");
    }
    // The streams that still hold the last version of an object. Their own
    // numbers can belong to others by now.
    for (size_t i = 0; ok && i < s->crates; ++i)
        if (c->number[i]) {
            const Found *f = s->v + s->crate[i].stream;
            bool own = found(s, f->id) == f;
            c->number[i] = own ? f->id : size++;
            place[i] = out->len;
            if (own) at[f->id] = place[i];
            ok = write_crate(c, c->number[i], s->crate + i);
        }
    if (ok) {
        size_t start = out->len;
        snprintf(line, sizeof line, "%d 0 obj\n<</Type/XRef/Size %d/W[1 4 3]/Root %d %d R/Length %zu>>\nstream\n", size,
                 size + 1, root.id, found(s, root.id) ? found(s, root.id)->generation : 0, 8 * ((size_t)size + 1));
        ok = print(out, line) && reserve(out, out->len + 8 * ((size_t)size + 1), MAX_COPY);
        for (int i = 0; ok && i <= s->top; ++i) {
            const Packed *p = inside(s, i);
            const Found *f = found(s, i);
            if (at[i]) ok = write_row(out, 1, at[i], f ? f->generation : 0);
            else if (p) ok = write_row(out, 2, (size_t)c->number[p->crate], (int)p->index);
            else ok = write_row(out, 0, 0, 0);
        }
        for (size_t i = 0; ok && i < s->crates; ++i)
            if (c->number[i] > s->top) ok = write_row(out, 1, place[i], s->v[s->crate[i].stream].generation);
        snprintf(line, sizeof line, "\nendstream\nendobj\nstartxref\n%zu\n%%%%EOF\n", start);
        ok = ok && write_row(out, 1, start, 0) && print(out, line);
    }
    mem_free(at);
    mem_free(place);
    return ok;
}

bool rewrite_file(Bytes in, Pool *pool, Anew *out)
{
    Scan s = {0};
    Obj root = {0}, sealed = {0}, from = {0};
    if (in.len > (256u << 20)) return false;
    bool ok = scan_file(&s, in, pool);
    for (int i = s.trailers - 1; ok && i >= 0; --i) {
        const Obj dict = s.trailer[i].dict, seal = field(dict, "Encrypt");
        if (!sealed.kind) sealed = seal;
        // The part of a linearized file that is read last can leave out the ID.
        if (seal.kind && !field(from, "ID").kind) from = dict;
        if (root.kind != REF) root = field(dict, "Root");
    }
    ok = ok && (!sealed.kind || lock_open(&out->lock, sealed, from, seen, &s));
    Copy c = {.s = &s, .lock = sealed.kind ? &out->lock : NULL, .end = in.data + in.len, .to = out};
    ok = ok && unpack_objects(&s, c.lock, pool) && index_objects(&s) &&
         (c.number = mem_zero(s.crates + 1, sizeof *c.number));
    if (ok && (root.kind != REF || found_object(&s, root).kind != DICT)) root = last_catalog(&s);
    int budget = 1 << 20;
    Obj catalog = root.kind == REF ? found_object(&s, root) : (Obj){0};
    ok = ok && catalog.kind == DICT && count_pages(&s, field(catalog, "Pages"), 0, &budget) > 0 &&
         print(&out->text, "%PDF-1.7\n") && write_copy(&c, root, catalog);
    // Strings are written in clear, streams are opened when somebody reads them.
    out->lock.strings = OPEN_DATA;
    if (!ok) anew_drop(out);
    mem_free(c.number);
    scan_drop(&s);
    return ok;
}

void anew_drop(Anew *a)
{
    for (size_t i = 0; i < a->owned; ++i) discard(a->own + i);
    mem_free(a->own);
    mem_free(a->extent);
    discard(&a->text);
    *a = (Anew){0};
}

// Some producers attach large, entirely uniform 8-bit soft masks.
// Verify the complete RunLength stream and the exact decoded extent
// before replacing the decoder with a uniform fill.
static int uniform_mask(fz_context *ctx, fz_image *img, fz_buffer *buf)
{
    Byte *data;
    size_t size = fz_buffer_storage(ctx, buf, &data);
    if (size < 3 || size > (64u << 20)) return -1;
    size_t left = (size_t)img->w * img->h;
    Byte value = data[1];
    for (size_t i = 0; i < size;) {
        unsigned tag = data[i++];
        if (tag == 128) return left ? -1 : value;
        size_t run = tag < 128 ? tag + 1 : 257 - tag;
        size_t bytes = tag < 128 ? run : 1;
        if (bytes > size - i || run > left) return -1;
        for (size_t j = 0; j < bytes; ++j)
            if (data[i++] != value) return -1;
        left -= run;
    }
    return -1;
}

// Retain the original mask geometry. Fitz still chooses the crop and
// subsampling level and handles transformed edges exactly as for RLE.
// Every subsampling cell, including partial cells, has the same mean.
typedef struct {
    fz_image base;
    fz_image *source;
    Byte value;
} ConstantMask;

static fz_pixmap *mask_tile(fz_context *ctx, fz_image *image, fz_irect *area, int w, int h, int *level)
{
    ConstantMask *mask = (ConstantMask *)image;
    int factor = level ? *level : 0;
    w = area ? area->x1 - area->x0 : image->w;
    h = area ? area->y1 - area->y0 : image->h;
    if (w <= 0 || h <= 0 || (unsigned)factor > 6) fz_throw(ctx, FZ_ERROR_LIMIT, "invalid mask region");
    w = ((w - 1) >> factor) + 1;
    h = ((h - 1) >> factor) + 1;
    fz_pixmap *pix = fz_new_pixmap(ctx, NULL, w, h, NULL, 1);
    memset(pix->samples, mask->value, (size_t)h * pix->stride);
    if (image->interpolate) pix->flags |= FZ_PIXMAP_FLAG_INTERPOLATE;
    else pix->flags &= ~FZ_PIXMAP_FLAG_INTERPOLATE;
    if (level) *level = 0;
    return pix;
}

static size_t mask_size(fz_context *ctx, fz_image *image)
{ return sizeof(ConstantMask) + fz_image_size(ctx, ((ConstantMask *)image)->source); }

static void mask_digest(fz_context *ctx, fz_image *image, unsigned char digest[16])
{
    fz_image *source = ((ConstantMask *)image)->source;
    source->get_digest(ctx, source, digest);
}

static void drop_mask(fz_context *ctx, fz_image *image) { fz_drop_image(ctx, ((ConstantMask *)image)->source); }

static fz_image *constant_mask(fz_context *ctx, fz_image *img, int value)
{
    if (value < 0) return NULL;
    ConstantMask *mask = fz_new_derived_image(ctx, img->w, img->h, 8, NULL, img->xres, img->yres, img->interpolate, 0,
                                              NULL, NULL, NULL, ConstantMask, mask_tile, mask_size, mask_digest,
                                              drop_mask);
    mask->source = fz_keep_image(ctx, img);
    mask->value = (Byte)value;
    return &mask->base;
}

static fz_buffer *large_image_data(fz_context *ctx, fz_image *img, int type, int threshold)
{
    if (img->w <= 0 || img->h <= 0 || img->bpc != 8 || img->use_decode || img->imagemask || img->use_colorkey ||
        (int64_t)img->w * img->h < threshold)
        return NULL;
    fz_compressed_buffer *c = fz_compressed_image_buffer(ctx, img);
    return c && c->params.type == type ? c->buffer : NULL;
}

static void clip_mask(fz_context *ctx, fz_device *dev, fz_image *img, fz_matrix m, fz_rect clip)
{
    Fallback *f = fz_user_context(ctx);
    fz_buffer *buf = large_image_data(ctx, img, FZ_IMAGE_RLD, 1 << 20);
    if (buf && img->n == 1 && !img->colorspace) {
        ImageCache *cache = &f->mask;
        if (cache->source != img) {
            clear_image(ctx, cache);
            cache->source = fz_keep_image(ctx, img);
            cache->reduced = constant_mask(ctx, img, uniform_mask(ctx, img, buf));
        }
        if (cache->reduced) img = cache->reduced;
    }
    f->clip_image_mask(ctx, dev, img, m, clip);
}

// Hook the color image callback. Explicit soft masks
// are already separate clipping operations. All compositing, ICC color
// conversion, clipping and final scaling remain with the draw device.
static void draw_image(fz_context *ctx, fz_device *dev, fz_image *img, fz_matrix m, float alpha, fz_color_params params)
{
    Fallback *f = fz_user_context(ctx);
    fz_buffer *buf = large_image_data(ctx, img, FZ_IMAGE_JPX, 16 << 20);
    if (buf && alpha > 0 && has_jpx_decoder() &&
        ((img->n == 3 && fz_colorspace_type(ctx, img->colorspace) == FZ_COLORSPACE_RGB) ||
         (img->n == 1 && fz_colorspace_type(ctx, img->colorspace) == FZ_COLORSPACE_GRAY))) {
        // Leave at least 2.5 source samples per destination pixel in
        // both directions. In particular, never reduce a zoomed-in crop.
        double w = 2.5 * (hypot(m.a, m.b) + 2);
        double h = 2.5 * (hypot(m.c, m.d) + 2);
        int level = 0;
        while (level < 6 && (img->w >> (level + 1)) >= w && (img->h >> (level + 1)) >= h) ++level;
        if (level && (int64_t)(img->w >> level) * (img->h >> level) <= (32 << 20)) {
            ImageCache *cache = &f->image;
            if (cache->source != img || cache->level != level) {
                clear_image(ctx, cache);
                cache->source = fz_keep_image(ctx, img);
                cache->level = level;
                cache->reduced = reduce_jpx(ctx, img, buf, level);
            }
            if (cache->reduced) img = cache->reduced;
        }
    }
    f->fill_image(ctx, dev, img, m, alpha, params);
}

static bool draw_page(Fallback *f, int number, int side, Frame *im)
{
    fz_context *ctx = f->ctx;
    pdf_page *page = NULL;
    fz_pixmap *pix = NULL;
    fz_device *dev = NULL;
    fz_var(page);
    fz_var(pix);
    fz_var(dev);
    fz_try(ctx)
    {
        repair_frame(ctx, pdf_lookup_page_obj(ctx, f->doc, number - 1));
        page = pdf_load_page(ctx, f->doc, number - 1);
        repair_forms(ctx, page);
#ifndef EMIPDF_NO_FONT_RUNS
        compact_fonts(ctx, page);
#endif
        fz_rect box = pdf_bound_page(ctx, page, FZ_CROP_BOX);
        if (!dimensions(im, box.x1 - box.x0, box.y1 - box.y0, side)) fz_throw(ctx, FZ_ERROR_LIMIT, "page dimensions");
        float k = (float)(side / fmax(im->width, im->height));
        fz_matrix m = {k, 0, 0, k, -k * box.x0, -k * box.y0};
        im->data = mem_picture((size_t)im->w * im->h * 3);
        if (!im->data) fz_throw(ctx, FZ_ERROR_SYSTEM, "page memory");
        pix = fz_new_pixmap_with_data(ctx, fz_device_rgb(ctx), im->w, im->h, NULL, 0, im->w * 3, im->data);
        fz_clear_pixmap_with_value(ctx, pix, 255);
        dev = fz_new_draw_device(ctx, fz_identity, pix);
        fz_set_user_context(ctx, f);
        f->fill_text = dev->fill_text;
        dev->fill_text = fill_text;
        f->stroke_text = dev->stroke_text;
        dev->stroke_text = stroke_text;
        f->clip_text = dev->clip_text;
        dev->clip_text = clip_text;
        f->clip_stroke_text = dev->clip_stroke_text;
        dev->clip_stroke_text = clip_stroke_text;
        f->fill_image = dev->fill_image;
        dev->fill_image = draw_image;
        f->clip_image_mask = dev->clip_image_mask;
        dev->clip_image_mask = clip_mask;
        shade_shapes(dev);
        pdf_run_page(ctx, page, dev, m, NULL);
        fz_close_device(ctx, dev);
    }
    fz_always(ctx)
    {
        clear_image(ctx, &f->image);
        clear_image(ctx, &f->mask);
        fz_drop_device(ctx, dev);
        fz_drop_pixmap(ctx, pix);
        pdf_drop_page(ctx, page);
    }
    fz_catch(ctx)
    {
        plain_page = fz_caught(ctx) == FZ_ERROR_ABORT;
        fz_report_error(ctx);
        mem_picture_free(im->data);
        im->data = NULL;
        return false;
    }
    return true;
}

bool fallback_page(Fallback *f, int number, int side, Frame *im)
{
    bool ok = draw_page(f, number, side, im);
    // It took too long with our refinements: once more without them.
    if (!ok && plain_page) ok = draw_page(f, number, side, im);
    plain_page = false;
    return ok;
}

void fallback_close(Fallback *f)
{
    if (!f) return;
    pdf_drop_document(f->ctx, f->doc);
    fz_drop_context(f->ctx);
    free(f);
}
