// SPDX-License-Identifier: AGPL-3.0-or-later
// The pixels of transparent layers (ISO 32000-1, 11.3 and 11.4). A layer that began with
// nothing is known from the picture that it gives on white paper, w, and that on black paper, k:
// its opacity is 1 - (w - k), and k is its colour times that. Normal marks only cover what lies
// below them, so that both pictures can be painted like pages, one after the other.
#include "layer.h"
#include "blend.h"
#include <string.h>

enum { ROWS = 32 };  // of pixels for each job

// Few pixels are done before another thread is awake.
static bool in_bands(Pool *pool, const Frame *window, Job job, const void *arg)
{
    const size_t area = (size_t)window->w * window->h;
    return parallel(area < 1 << 14 ? NULL : pool, (window->h + ROWS - 1) / ROWS, job, (void *)arg);
}

static inline Byte *row_at(const Frame *im, int x, int y)
{ return im->data ? im->data + 3 * ((size_t)y * im->w + x) : NULL; }

static inline Byte level(float v) { return (Byte)(v <= 0 ? 0 : v < 1 ? 255 * v + .5f : 255); }

// The sum of three channels
static inline int all(const Byte *p) { return p[0] + p[1] + p[2]; }

static bool copy_rows(void *arg, int band, int slot)
{
    (void)slot;
    const Layer *l = arg;
    const int w = l->marks.white.w, h = l->marks.white.h;
    for (int y = band * ROWS; y < h && y < (band + 1) * ROWS; ++y) {
        memcpy(row_at(&l->marks.white, 0, y), row_at(&l->below.white, l->x0, l->y0 + y), 3 * (size_t)w);
        if (l->marks.black.data)
            memcpy(row_at(&l->marks.black, 0, y), row_at(&l->below.black, l->x0, l->y0 + y), 3 * (size_t)w);
    }
    return true;
}

bool layer_copy(Pool *pool, const Layer *l) { return in_bands(pool, &l->marks.white, copy_rows, l); }

// What a pixel of a page becomes under a layer. Where the layer was painted on a copy it is the copy.
typedef enum { COVER, TIMES, LIGHTEN_UP, EXCLUDE, REPLACE } Way;
static inline float under(Way way, float q, float w, float k)
{
    const float part = q * (1 / 255.f);
    return way == COVER ? k + part * (w - k) : way == TIMES ? part * w : way == LIGHTEN_UP ? q + k - part * k
           : way == EXCLUDE ? q + k - 2 * part * k : w;
}

static inline void put_way(Way way, Byte *q, const Byte *w, const Byte *k, const float *cover, float alpha, int n)
{
    if (!cover) {
        for (int i = 0; i < 3 * n; ++i) q[i] = (Byte)(q[i] + alpha * (under(way, q[i], w[i], k[i]) - q[i]) + .5f);
        return;
    }
    for (int x = 0; x < n; ++x) {
        const float a = alpha * cover[x];
        if (!(a > 0)) continue;
        for (int i = 3 * x; i < 3 * x + 3; ++i)
            q[i] = (Byte)(q[i] + a * (under(way, q[i], w[i], k[i]) - q[i]) + .5f);
    }
}

static void put_row(Way way, Byte *q, const Byte *w, const Byte *k, const float *cover, float alpha, int n)
{
    switch (way) {
    case COVER: put_way(COVER, q, w, k, cover, alpha, n); break;
    case TIMES: put_way(TIMES, q, w, k, cover, alpha, n); break;
    case LIGHTEN_UP: put_way(LIGHTEN_UP, q, w, k, cover, alpha, n); break;
    case EXCLUDE: put_way(EXCLUDE, q, w, k, cover, alpha, n); break;
    case REPLACE:
        if (!cover && alpha == 1) memcpy(q, w, 3 * (size_t)n);
        else put_way(REPLACE, q, w, k, cover, alpha, n);
    }
}

// The colour times the opacity, and the opacity, of a pixel on both papers. One of a page is opaque.
static inline BlendPixel seen(const Byte *w, const Byte *k)
{
    if (!k) k = w;
    const float part = 1 / 255.f;
    return (BlendPixel){k[0] * part, k[1] * part, k[2] * part, 1 - (float)(all(w) - all(k)) * (part / 3)};
}

static inline float within(float v, float most) { return v < 0 ? 0 : v > most ? most : v; }

// The marks of a group that has been painted on a copy, without the part of the copy (11.4.8).
static inline BlendPixel taken_out(BlendPixel all_of_it, BlendPixel ground, float opacity)
{
    if (!(all_of_it.a > 0)) return (BlendPixel){0};
    const float rest = 1 - opacity, k = (opacity + ground.a * rest) / all_of_it.a;
    return (BlendPixel){within(k * all_of_it.r - rest * ground.r, opacity),
                        within(k * all_of_it.g - rest * ground.g, opacity),
                        within(k * all_of_it.b - rest * ground.b, opacity), opacity};
}

static void blend_pixels(const Layer *l, int y)
{
    const int n = l->marks.white.w;
    Byte *q = row_at(&l->below.white, l->x0, l->y0 + y), *p = row_at(&l->below.black, l->x0, l->y0 + y);
    const Byte *w = row_at(&l->marks.white, 0, y), *k = row_at(&l->marks.black, 0, y);
    const Byte *own_w = l->own ? row_at(&l->own->white, 0, y) : NULL;
    const Byte *own_k = l->own ? row_at(&l->own->black, 0, y) : NULL;
    const float *cover = l->cover ? l->cover + (size_t)y * n : NULL;
    for (int i = 0, x = 0; x < n; ++x, i += 3) {
        const float a = l->alpha * (cover ? cover[x] : 1);
        if (!(a > 0)) continue;
        const BlendPixel ground = seen(q + i, p ? p + i : NULL);
        BlendPixel top = seen(w + i, k ? k + i : NULL);
        if (own_w) top = taken_out(top, ground, seen(own_w + i, own_k ? own_k + i : NULL).a);
        if (!(top.a > 0)) continue;
        top = (BlendPixel){a * within(top.r, top.a), a * within(top.g, top.a), a * within(top.b, top.a), a * top.a};
        const BlendPixel v = blend_over(ground, top, l->mode);
        const float rest = p ? 1 - v.a : 0;
        q[i] = level(v.r + rest);
        q[i + 1] = level(v.g + rest);
        q[i + 2] = level(v.b + rest);
        if (!p) continue;
        p[i] = level(v.r);
        p[i + 1] = level(v.g);
        p[i + 2] = level(v.b);
    }
}

static bool put_rows(void *arg, int band, int slot)
{
    (void)slot;
    const Layer *l = arg;
    const int n = l->marks.white.w, h = l->marks.white.h;
    const bool page = !l->below.black.data;
    const Way way = l->copied ? REPLACE : l->mode == NORMAL ? COVER : l->mode == MULTIPLY ? TIMES
                    : l->mode == SCREEN ? LIGHTEN_UP : EXCLUDE;
    const bool simple = l->mode == NORMAL || (page && !l->copied && (way != EXCLUDE || l->mode == EXCLUSION));
    for (int y = band * ROWS; y < h && y < (band + 1) * ROWS; ++y) {
        if (!simple) {
            blend_pixels(l, y);
            continue;
        }
        const Byte *w = row_at(&l->marks.white, 0, y), *k = l->marks.black.data ? row_at(&l->marks.black, 0, y) : w;
        const float *cover = l->cover ? l->cover + (size_t)y * n : NULL;
        put_row(way, row_at(&l->below.white, l->x0, l->y0 + y), w, k, cover, l->alpha, n);
        if (!page) put_row(way, row_at(&l->below.black, l->x0, l->y0 + y), l->copied ? k : w, k, cover, l->alpha, n);
    }
    return true;
}

bool layer_put(Pool *pool, const Layer *l) { return in_bands(pool, &l->marks.white, put_rows, l); }

// What a mark hides of the others before it was painted on the ground: it takes their place (11.4.6).
static void knock_row(Byte *q, const Byte *mark, const Byte *ground, float paper, const float *shape, int n)
{
    for (int x = 0; x < n; ++x)
        for (int i = 3 * x; i < 3 * x + 3; ++i) {
            const float g = ground ? ground[i] : paper, v = q[i] + (mark[i] - g) + shape[x] * (g - q[i]) + .5f;
            q[i] = (Byte)(v < 0 ? 0 : v > 255 ? 255 : v);
        }
}

static bool knock_rows(void *arg, int band, int slot)
{
    (void)slot;
    const Knockout *k = arg;
    const int n = k->mark.white.w, h = k->mark.white.h;
    for (int y = band * ROWS; y < h && y < (band + 1) * ROWS; ++y) {
        const float *shape = k->shape + (size_t)y * n;
        const Byte *white = k->ground ? row_at(&k->ground->white, k->left, k->top + y) : NULL,
                   *black = k->ground ? row_at(&k->ground->black, k->left, k->top + y) : NULL;
        const Byte *mark = row_at(&k->mark.white, 0, y);
        knock_row(row_at(&k->group.white, k->x0, k->y0 + y), mark, white, 255, shape, n);
        if (!k->group.black.data) continue;
        if (k->mark.black.data) mark = row_at(&k->mark.black, 0, y);
        knock_row(row_at(&k->group.black, k->x0, k->y0 + y), mark, black, 0, shape, n);
    }
    return true;
}

bool layer_knock(Pool *pool, const Knockout *k) { return in_bands(pool, &k->mark.white, knock_rows, k); }

typedef struct {
    const Sheet *marks;
    const float *lut;
    float *cover;
    bool alpha;
} Light;

static bool shape_rows(void *arg, int band, int slot)
{
    (void)slot;
    const Light *l = arg;
    const int n = l->marks->white.w, h = l->marks->white.h;
    for (int y = band * ROWS; y < h && y < (band + 1) * ROWS; ++y) {
        const Byte *w = row_at(&l->marks->white, 0, y), *k = row_at(&l->marks->black, 0, y);
        float *cover = l->cover + (size_t)y * n;
        if (!k)
            for (int x = 0; x < n; ++x) cover[x] = w[3 * x] * (1 / 255.f);
        else
            for (int x = 0; x < n; ++x)
                cover[x] = within(1 - (float)(all(w + 3 * x) - all(k + 3 * x)) * (1 / 765.f), 1);
    }
    return true;
}

bool layer_shape(Pool *pool, const Sheet *marks, float *cover)
{ return in_bands(pool, &marks->white, shape_rows, &(Light){marks, NULL, cover, false}); }

static bool light_rows(void *arg, int band, int slot)
{
    (void)slot;
    const Light *l = arg;
    const int n = l->marks->white.w, h = l->marks->white.h;
    for (int y = band * ROWS; y < h && y < (band + 1) * ROWS; ++y) {
        const Byte *w = row_at(&l->marks->white, 0, y), *k = row_at(&l->marks->black, 0, y);
        float *cover = l->cover + (size_t)y * n;
        for (int x = 0; x < n; ++x, w += 3) {
            int v = (30 * w[0] + 59 * w[1] + 11 * w[2] + 50) / 100;
            if (l->alpha) v = 255 - (all(w) - all(k + 3 * x) + 1) / 3;
            cover[x] *= l->lut[v < 0 ? 0 : v > 255 ? 255 : v];
        }
    }
    return true;
}

bool layer_light(Pool *pool, const Sheet *light, bool alpha, const float lut[256], float *cover)
{ return in_bands(pool, &light->white, light_rows, &(Light){light, lut, cover, alpha && light->black.data}); }
