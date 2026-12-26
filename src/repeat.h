// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "paint.h"
#include "blend.h"

// Cached geometry can refer to immutable programs of the current scene.
static inline void repeat_forget(Pool *pool)
{
    Keepsake *k = pool_keepsake(pool, KEEP_CELL);
    if (k && k->data) {
        k->drop(k->data);
        *k = (Keepsake){0};
    }
}

// Instantiate a colour-free vector program using immutable scene paths.
static inline bool repeat_tint(Scene *scene, Program *out, const Program *source, Color ink, unsigned limit)
{
    if (scene->nodes >= limit || !source->complete || !source->pattern || source->rich || source->group) return false;
    unsigned n = 0;
    for (const Draw *d = source->first; d; d = d->next) {
        // The probe ink is outside DeviceRGB. Only inherited paints
        // can carry it through the parser. In particular a colour set
        // explicitly inside a malformed stencil is not replaced.
        if ((d->kind != FILL && d->kind != STROKE) || d->ink.pattern || d->ink.mask || d->ink.color.r != -1 ||
            d->ink.color.g != -1 || d->ink.color.b != -1 || ++n > limit - scene->nodes)
            return false;
    }
    if (!n) return false;
    Draw *copies = take(&scene->arena, n, sizeof *copies);
    if (!copies) return false;
    *out = *source;
    out->first = copies;
    out->last = copies + n - 1;
    scene->nodes += n;
    for (const Draw *d = source->first; d; d = d->next, ++copies) {
        *copies = *d;
        copies->ink.color = ink;
        copies->next = d->next ? copies + 1 : NULL;
    }
    return true;
}

// For a colour-free leaf the only varying input is its ink. Intern
// recent uses without retaining a full graphics state per colour.
typedef struct {
    const Program *source;
    Program *dyed;
} InkUse;
typedef struct {
    InkUse uses[64];
    unsigned next;
} InkPalette;
static inline Program *repeat_ink(Scene *scene, InkPalette **saved, const Program *source, Color ink, unsigned limit)
{
    if (!source || !source->complete || !source->pattern || source->rich || source->group) return NULL;
    InkPalette *p = *saved;
    if (p)
        for (int i = 0; i < 64; ++i) {
            const InkUse *entry = p->uses + i;
            if (entry->source != source) continue;
            Color c = entry->dyed->first->ink.color;
            if (ink.r == c.r && ink.g == c.g && ink.b == c.b) return entry->dyed;
        }
    Program use;
    if (!limit || !repeat_tint(scene, &use, source, ink, limit - 1)) return NULL;
    if (!p) {
        *saved = p = take(&scene->arena, 1, sizeof *p);
        if (!p) return NULL;
        *p = (InkPalette){0};
    }
    Program *out = take(&scene->arena, 1, sizeof *out);
    if (!out) return NULL;
    *out = use;
    ++scene->nodes;
    p->uses[p->next++ % 64] = (InkUse){source, out};
    return out;
}

// Premultiplied cell colour and coverage for the transparency compositor.
// The caller owns the returned window and applies the draw's transparency.
const Placed *repeat_source(Arena *arena, Placed op, Blend mode, bool empty);
BlendPixel *repeat_layer(Pool *pool, Placed op, int x, int y, int w, int h);

// Exact periodic integration for axis-parallel colored rectangles. A
// zero return declines without touching the image, -1 aborts the page.
int repeat_fill(Pool *pool, Frame *im, const Placed *op, Box clip);

// Filter one complete period of a standalone pattern resource. Pixels
// have unassociated RGB and alpha in PDF image order.
bool tile_texture(Bytes data, int w, int h, Byte *rgb, Byte *alpha);

// Draw a form of pattern marks or combine consecutive uses at one phase.
// Return the number of draws consumed, zero to decline, or -1 to abort.
int repeat_run(Pool *pool, Frame *im, const Placed *v, int count);
bool repeat_apart(const Frame *im, const Placed *v, int count);

// Reuse a complete rendered period for cells containing images or shadings.
struct Renderer;
typedef bool (*DrawCells)(struct Renderer *, Frame *, const Program *, Matrix);
bool repeat_box(Pool *pool, struct Renderer *r, DrawCells draw, Frame *im, const Placed *op);
bool repeat_picture(Pool *pool, struct Renderer *r, DrawCells draw, Frame *im, const Program *source, Matrix world);
