// SPDX-License-Identifier: AGPL-3.0-or-later
#include "backdrop.h"
#include <string.h>

typedef struct {
    Color color;
    bool even;
    Matrix ctm;
    Box bounds;
    Path path;
    bool rect;
} Layer;

struct Backdrop {
    int w, h, n;
    Byte *pixels;
    Layer *items;
    Arena arena;
};

void backdrop_drop(Backdrop *cache)
{
    if (!cache) return;
    reset(&cache->arena);
    mem_free(cache);
}

// Equivalent rectangles can start at any corner, wind either way and
// close explicitly or implicitly. Their clipped device box fully specifies
// the primitive drawn by the rectangle rasterizer.
static bool rectangle_key(const Placed *op, Box *bounds)
{
    Box box;
    if (!axial(op->ctm) || !path_box(op->draw->path, &box)) return false;
    *bounds = intersect(op->bounds, mapped_box(op->ctm, box));
    return true;
}

static bool matches(const Backdrop *cache, const Frame *im, List list)
{
    if (!cache || cache->w != im->w || cache->h != im->h || cache->n != list.prefix) return false;
    for (int i = 0; i < cache->n; ++i) {
        const Layer *l = cache->items + i;
        const Placed *op = list.v + i;
        const Draw *d = op->draw;
        if (memcmp(&l->color, &d->ink.color, sizeof l->color)) return false;
        if (l->rect) {
            Box bounds;
            if (!rectangle_key(op, &bounds) || memcmp(&l->bounds, &bounds, sizeof bounds)) return false;
            continue;
        }
        if (l->even != d->even || l->path.n != d->path.n || memcmp(&l->ctm, &op->ctm, sizeof l->ctm) ||
            memcmp(&l->bounds, &op->bounds, sizeof l->bounds))
            return false;
        for (int j = 0; j < l->path.n; ++j) {
            const Vertex *a = l->path.v + j, *b = d->path.v + j;
            if (a->verb != b->verb || a->p.x != b->p.x || a->p.y != b->p.y) return false;
        }
    }
    return true;
}

const Byte *backdrop(Backdrop **slot, Pool *pool, const Frame *im, List list)
{
    size_t size = (size_t)im->w * im->h * 3;
    int n = list.prefix, vertices = 0;
    // Bound a retained RGB snapshot to four megapixels, plus the
    // structural key. Tiny lists cost less to replay than to compare.
    if (n <= 0 || n > 4096 || size > (12u << 20)) return NULL;
    for (int i = 0; i < n; ++i) {
        const Draw *d = list.v[i].draw;
        if (d->kind != FILL || d->clip || !plain(d->ink) || d->path.n < 1 || (vertices += d->path.n) > 100000)
            return NULL;
    }
    if (vertices < 256) return NULL;
    if (matches(*slot, im, list)) return (*slot)->pixels;

    Backdrop *entry = mem_zero(1, sizeof *entry);
    if (!entry) return NULL;
    entry->w = im->w;
    entry->h = im->h;
    entry->n = n;
    entry->items = take(&entry->arena, n, sizeof *entry->items);
    entry->pixels = take(&entry->arena, size, 1);
    if (!entry->items || !entry->pixels) goto fail;
    for (int i = 0; i < n; ++i) {
        const Placed *op = list.v + i;
        const Draw *d = op->draw;
        Layer *l = entry->items + i;
        *l = (Layer){.color = d->ink.color, .even = d->even, .ctm = op->ctm, .bounds = op->bounds};
        if ((l->rect = rectangle_key(op, &l->bounds))) continue;
        Vertex *v = take(&entry->arena, d->path.n, sizeof *v);
        if (!v) goto fail;
        memcpy(v, d->path.v, (size_t)d->path.n * sizeof *v);
        l->path = (Path){v, d->path.n};
    }
    Frame target = *im;
    target.data = entry->pixels;
    if (!paint(pool, &target, list.v, n, true)) goto fail;
    backdrop_drop(*slot);
    *slot = entry;
    return entry->pixels;
fail:
    backdrop_drop(entry);
    return NULL;
}
