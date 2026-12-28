// SPDX-License-Identifier: AGPL-3.0-or-later
// Marks, groups and soft masks composed in strips (ISO 32000-1, 11.3 to 11.5). Each thread mixes some rows
// of the picture with all marks that touch them, one after the other, so that what it works on
// stays in its cache. A group gets rows of its own, which then are put on those below. Where many neighbours
// are alike, one pixel is mixed for all of them.
#include "strips.h"
#include "coverage.h"
#include "mark.h"
#include "paint.h"
#include "repeat.h"
#include <stdatomic.h>
#include <string.h>

enum { SLOTS = 256, CALCULATORS = 64, MOST_ROWS = 24, FEW_ROWS = 8, LIGHTS = 4 };
enum { WIDE = 32 };  // the pixels of a block in a row

typedef struct StripJob StripJob;

// Where what the pixels of a block, those in all rows of a level, have can be found: in the row that has one pixel for
// each block, as they are all alike, or in the rows, or in both. Untouched ones have what they had in the beginning.
enum { UNTOUCHED = 0, ALIKE = 1, VARIED = 2 };

// The planes of a level.
enum { COLORS = 7, OPACITY = 8, OWN = 16, SHAPE = 32, HELD = 64 + 128, PLANES = 8 };

// The rows of a group, or of the page. A plane for each channel, and two for those who ask: how much of a
// pixel the group itself has painted, without what lay below it, and which part of it belongs to
// the group, however little of that is seen. Two more for a group with a clip that is no box say
// which part of a pixel that leaves, and which part of its samples: for a block 1 if it is all
// of them. Windows begin and end with whole LANES.
typedef struct Level {
    Planes all;  // without the opacity if that is 1 everywhere
    float *own, *shape, *held, *samples;
    Byte *state;            // of each block
    int stride, left, few;  // left: where the first block begins, few: how far before the rows that of the blocks is
    Window win;
    const StripJob *picture;  // what lies there in the beginning is that,
    struct Level *initial;    // what another level has,
    BlendPixel background;    // or one colour
    Box domain;
    bool knockout, gray, fractional;
} Level;
typedef struct {
    float *v;
    size_t n;
} Room;

// One row of a mark.
typedef struct {
    Planes ink, ground;
    float *shape, *part;  // how much of each pixel is the mark's, and how much of that is seen
} Row;

// What a soft mask lets through of the pixels of a window that has whole blocks, in the first plane.
typedef struct {
    const Mask *mask;
    int strip;
    Level level;
    Room room;
} Light;

typedef struct {
    const StripJob *job;
    int strip, slot;
    Room room[SLOTS];
    Row line;     // in one array, ink.v[0]
    int *counts;  // for the blocks of a mark
    Byte *way;    // and what it has in them
    int width, next_light;
    Light light[LIGHTS];
    Cover cover;
    Byte *black, *white;
    BlendPixel *tile;
    uint64_t *bits, *other;
    uint64_t *inside;  // what a chain of clips leaves of a window
    const Clip *chain;
    Window whole;
    int zoom;
    size_t pixels, tiles, words, insides;
    Registers *bank[CALCULATORS];
} Scratch;

struct StripJob {
    Pool *pool;
    atomic_int *ended;  // strips
    const Sequence *seq;
    Settled *outlines;
    Frame *im, *black;  // the same on black paper, or NULL
    Window marks, out;  // in samples, and in pixels
    int zoom, rows, first, strips;
    bool page;
    Scratch *scratch;
    Byte *before, *changed;  // what was there, and in which strips it is no more
};

// A mark in a strip, and the picture of it that its rows are read from: the pixels of a window, and how far
// apart the rows are.
typedef struct {
    const Node *node;
    Level *under;
    Level layer;   // with a stride of 0 if there is none
    Level *light;  // or NULL if all of it is seen
    Window from;
    const Byte *black, *white;
    const BlendPixel *tile;
    size_t stride;
} Mark;

// ---- Rows and blocks -----------------------------------------------------

static inline int least(int a, int b) { return a < b ? a : b; }
static inline int most(int a, int b) { return a > b ? a : b; }
static inline Planes shifted(Planes p, ptrdiff_t by)
{
    for (int k = 0; k < CHANNELS; ++k)
        if (p.v[k]) p.v[k] += by;
    return p;
}
static inline Window aligned(Window w)
{
    const int x = w.x & -LANES;
    return (Window){x, w.y, lanes(w.x + w.w) - x, w.h};
}
static inline int block_start(int x) { return x & -WIDE; }
static inline int block_end(int x, int end) { return least(block_start(x) + WIDE, end); }
static inline Byte *state_at(const Level *l, int x) { return l->state + (x - l->left) / WIDE; }

// Some pixels of a row, or those that stand for so many blocks from one on.
typedef struct {
    int x, y, n;
    bool blocks;
} Stretch;
static inline ptrdiff_t place_of(const Level *l, Stretch s)
{
    if (s.blocks) return (s.x - l->left) / WIDE - l->few;
    return (ptrdiff_t)(s.y - l->win.y) * l->stride + (s.x - l->left);
}
static inline ptrdiff_t block_place(const Level *l, int x) { return place_of(l, (Stretch){.x = x, .blocks = true}); }
static inline ptrdiff_t pixel_place(const Level *l, int x, int y) { return place_of(l, (Stretch){.x = x, .y = y}); }
static inline Planes level_row(const Level *l, int x, int y) { return shifted(l->all, pixel_place(l, x, y)); }

static void fill_row(Planes p, BlendPixel v, int n)
{
    const float c[] = {v.r, v.g, v.b, v.a};
    for (int k = 0; k < CHANNELS; ++k)
        for (int i = 0; p.v[k] && i < n; ++i) p.v[k][i] = c[k];
}
static void copy_row(Planes to, Planes from, int n)
{
    for (int k = 0; k < CHANNELS; ++k)
        if (!to.v[k]) continue;
        else if (from.v[k]) memcpy(to.v[k], from.v[k], (size_t)n * sizeof(float));
        else
            for (int i = 0; i < n; ++i) to.v[k][i] = 1;
}

// The colour of a block whose pixels are alike.
static inline BlendPixel color_of(const Level *l, int x)
{
    const Planes p = shifted(l->all, block_place(l, x));
    return (BlendPixel){*p.v[0], *p.v[1], *p.v[2], p.v[3] ? *p.v[3] : 1};
}

static bool one_color(const Byte *p, size_t pitch, int n, int rows)
{
    for (int y = 0; y < rows; ++y, p += pitch)
        if (memcmp(p, p + 3, 3 * (size_t)(n - 1)) || (y && memcmp(p, p - pitch, 3))) return false;
    return true;
}

// The part of a block that the picture has. Beyond its sides there is nothing.
static void load_block(Level *l, int x)
{
    const StripJob *job = l->picture;
    const int from = most(x, job->marks.x), n = least(x + WIDE, job->marks.x + job->marks.w) - from;
    const size_t pitch = 3 * (size_t)job->im->w, at = (size_t)l->win.y * pitch + 3 * (size_t)from;
    const Byte *white = job->im->data + at, *black = job->black ? job->black->data + at : NULL;
    if (one_color(white, pitch, n, l->win.h) && (!black || one_color(black, pitch, n, l->win.h))) {
        mix_load(shifted(l->all, block_place(l, x)), white, black, 1);
        return;
    }
    *state_at(l, x) = VARIED;
    for (int y = l->win.y; y < l->win.y + l->win.h; ++y, white += pitch, black = black ? black + pitch : NULL) {
        if (n < WIDE) fill_row(level_row(l, x, y), (BlendPixel){0}, WIDE);
        mix_load(level_row(l, from, y), white, black, n);
    }
}

// Put into a block what its level begins with. One colour is there from the start.
static void begin_block(Level *l, int x)
{
    Byte *state = state_at(l, x);
    Level *from = l->initial;
    x = block_start(x);
    *state = ALIKE;
    if (l->picture) load_block(l, x);
    if (!from) return;
    if (!*state_at(from, x)) begin_block(from, x);
    *state = *state_at(from, x);
    if (*state & ALIKE) {
        *state = ALIKE;
        copy_row(shifted(l->all, block_place(l, x)), shifted(from->all, block_place(from, x)), 1);
        return;
    }
    for (int y = l->win.y; y < l->win.y + l->win.h; ++y) {
        copy_row(level_row(l, x, y), level_row(from, x, y), WIDE);
        if (l->own) memset(l->own + pixel_place(l, x, y), 0, WIDE * sizeof(float));
        if (l->shape) memset(l->shape + pixel_place(l, x, y), 0, WIDE * sizeof(float));
    }
}

// Some blocks are to be read in rows, and with apart written.
static void spread(Level *l, int x, int end, bool apart)
{
    for (; x < end; x = block_end(x, end)) {
        Byte *state = state_at(l, x);
        if (!*state) begin_block(l, x);
        if (*state == ALIKE) {
            float *const planes[PLANES] = {l->all.v[0], l->all.v[1], l->all.v[2], l->all.v[3], l->own, l->shape};
            for (int k = 0; k < PLANES; ++k) {
                float *p = planes[k] ? planes[k] + pixel_place(l, block_start(x), l->win.y) : NULL;
                const float v = p ? planes[k][block_place(l, x)] : 0;
                for (int y = 0; p && y < l->win.h; ++y, p += l->stride)
                    for (int i = 0; i < WIDE; ++i) p[i] = v;
            }
        }
        *state = apart ? VARIED : *state | VARIED;
    }
}

static bool level_begin(Room *room, Level *l, Window w, unsigned planes)
{
    const int left = block_start(w.x), blocks = (w.x + w.w - left + WIDE - 1) / WIDE;
    const bool colored = !l->picture && !l->initial;
    const BlendPixel c = colored ? l->background : (BlendPixel){0};
    const float ground[PLANES] = {c.r, c.g, c.b, c.a};
    float **const at[PLANES] = {l->all.v, l->all.v + 1, l->all.v + 2, l->all.v + 3,
                                &l->own,  &l->shape,    &l->held,     &l->samples};
    l->few = lanes(blocks) + LANES;
    l->win = w;
    l->left = left;
    l->stride = blocks * WIDE;
    const size_t plane = (size_t)l->few + (size_t)l->stride * (size_t)w.h,
                 need = plane * (size_t)__builtin_popcount(planes) + (size_t)blocks;
    if (room->n < need) {
        mem_free(room->v);
        room->v = mem_new(need, sizeof *room->v);
        room->n = room->v ? need : 0;
        if (!room->v) return false;
    }
    float *v = room->v;
    for (int k = 0; k < PLANES; ++k) {
        *at[k] = planes >> k & 1 ? v + l->few : NULL;
        for (int i = 0; *at[k] && i < l->few; ++i) v[i] = ground[k];
        v += *at[k] ? plane : 0;
    }
    l->state = (Byte *)v;
    memset(l->state, UNTOUCHED, (size_t)blocks);
    return true;
}

static bool line_ready(Scratch *sc, int width)
{
    enum { ROWS = 2 * CHANNELS + 2 };
    if (sc->width >= width) return true;
    const size_t n = (size_t)lanes(width) + WIDE, blocks = n / WIDE + LANES + 2;
    mem_free(sc->line.ink.v[0]);
    float *v = mem_zero(n * ROWS + 3 * blocks, sizeof *v);
    sc->line.ink.v[0] = v;
    sc->width = v ? width : 0;
    if (!v) return false;
    for (int k = 0; k < CHANNELS; ++k, v += n) {
        sc->line.ink.v[k] = v;
        sc->line.ground.v[k] = v + CHANNELS * n;
    }
    sc->line.shape = v + CHANNELS * n;
    sc->line.part = sc->line.shape + n;
    sc->counts = (int *)(sc->line.part + n);
    sc->way = (Byte *)(sc->counts + 2 * blocks);
    return true;
}

// Which marks touch a strip, one after the other.
static inline const Node *listed(const Sequence *s, int strip, int *at)
{ return *at < s->begin[strip + 1] ? s->list[(*at)++] : NULL; }
static inline const Node *first_mark(const Sequence *s, int strip, int *at)
{
    if (!s->list) return s->first;
    *at = s->begin[strip];
    return listed(s, strip, at);
}
static inline const Node *next_mark(const Sequence *s, const Node *n, int strip, int *at)
{ return s->list ? listed(s, strip, at) : n->next; }

// ---- Where the colours come from -----------------------------------------

// In source-over, white minus black is the uncovered fraction.
static inline float opacity(const Byte *black, const Byte *white)
{ return (765 + black[0] + black[1] + black[2] - white[0] - white[1] - white[2]) / 765.f; }

static bool picture_source(Mark *m, Scratch *sc, Window w)
{
    const Node *n = m->node;
    const size_t size = area(w);
    const int zoom = n->zoom;
    const bool both = n->image_alpha && (n->stencil || !n->plane_opaque);
    if (sc->pixels < size) {
        mem_free(sc->black);
        mem_free(sc->white);
        sc->black = mem_new(size, 3);
        sc->white = mem_new(size, 3);
        sc->pixels = sc->black && sc->white ? size : 0;
        if (!sc->pixels) return false;
    }
    Draw d = *n->draw;
    d.ink = (Ink){.alpha = 1, .color = n->ink.color};
    d.clip = n->clips;
    Box b = intersect(n->bounds, frame_box(w));
    b = (Box){b.x0 - w.x, b.y0 - w.y, b.x1 - w.x, b.y1 - w.y};
    const Placed op = {&d, local(n->ctm, w), local((Matrix){zoom, 0, 0, zoom, 0, 0}, w), b};
    for (int k = 0; k <= both; ++k) {
        Frame out = {.data = k ? sc->white : sc->black, .w = w.w, .h = w.h};
        memset(out.data, k ? 255 : 0, size * 3);
        if (!image_draw_plane(&out, &op, n->plane)) return false;
    }
    m->black = sc->black;
    m->white = both ? sc->white : NULL;
    return true;
}

static bool holds(Window a, Window b)
{ return a.x <= b.x && a.y <= b.y && a.x + a.w >= b.x + b.w && a.y + a.h >= b.y + b.h; }

// The samples of a window that a chain of clips leaves. The next mark often lies in the same clips, or in one more:
// if it is seen elsewhere, they are read for all of the strip.
static bool inside_clips(Scratch *sc, const Node *n, Window w)
{
    const StripJob *job = sc->job;
    const Matrix grown = {n->zoom, 0, 0, n->zoom, 0, 0};
    const Clip *known = sc->chain && sc->zoom == n->zoom ? sc->chain : NULL;
    if (known && clip_up(n->clips, known->depth) != known) known = NULL;
    if (!known || !holds(sc->whole, w)) {
        const int k = n->zoom / job->zoom;
        const Window all = job->marks, s = common(all, (Window){all.x, (job->first + sc->strip) * job->rows, all.w, job->rows}),
                     strip = {s.x * k, s.y * k, s.w * k, s.h * k};
        sc->whole = known && holds(strip, w) ? strip : w;
        sc->zoom = n->zoom;
        known = NULL;
    }
    const size_t size = area(sc->whole);
    if (sc->insides < size) {
        mem_free(sc->inside);
        sc->inside = mem_new(2 * size, sizeof *sc->inside);
        sc->insides = sc->inside ? size : 0;
        if (!sc->inside) return false;
    }
    uint64_t *all = sc->inside, *one = all + size;
    if (!known) memset(all, 255, size * sizeof *all);
    for (const Clip *c = n->clips; c != known; c = c->parent) {
        sc->chain = NULL;
        memset(one, 0, size * sizeof *one);
        const Matrix m = local(concat(grown, c->ctm), sc->whole);
        if (!mark_coverage(one, sc->whole.w, sc->whole.h, c->path, m, c->even)) return false;
        for (size_t i = 0; i < size; ++i) all[i] &= one[i];
    }
    sc->chain = n->clips;
    return true;
}

// How much of each pixel a fill, a line or a whole group covers within clips that are no boxes: 64 samples of each. Of
// a line whose dashes nobody can see an even share is painted, by its outline, and samples only tell what the clips
// leave of that.
static bool clipped_cover(const Node *n, Scratch *sc, Window w)
{
    const size_t size = area(w);
    const Matrix ctm = local(n->ctm, w);
    const Draw *d = n->draw;
    if (sc->words < size) {
        mem_free(sc->bits);
        mem_free(sc->other);
        sc->bits = mem_new(size, sizeof *sc->bits);
        sc->other = mem_new(size, sizeof *sc->other);
        sc->words = sc->bits && sc->other ? size : 0;
        if (!sc->words) return false;
    }
    uint64_t *bits = sc->bits;
    Cover *cover = &sc->cover;
    const bool settled = n->outline && d->kind == STROKE;
    memset(bits, (d->kind == FILL || d->kind == STROKE) && !settled ? 0 : 255, size * sizeof *bits);
    Builder outline = {0};
    bool ok = true;
    if (settled) ok = settled_cover(sc->job->outlines, n->outline - 1, sc->slot, w.x, w.y, w.w, w.h, cover);
    else if (d->kind == STROKE) {
        // What is laid out already has its place on the page, not in this window.
        const bool laid = n->dashes || n->border.n;
        if (n->dashes) ok = dashes_in(&outline, n->dashes, frame_box(w));
        else if (!laid) ok = stroke_outline(&outline, d->path, ctm, d->pen, .01);
        ok = ok && mark_coverage(bits, w.w, w.h, n->border.n ? n->border : view_path(&outline),
                                 laid ? local(IDENTITY, w) : IDENTITY, false);
    } else if (d->kind == FILL) ok = mark_coverage(bits, w.w, w.h, d->path, ctm, d->even);
    ok = ok && inside_clips(sc, n, w);
    for (int y = 0; ok && y < w.h; ++y) {
        const uint64_t *in = sc->inside + (size_t)(w.y + y - sc->whole.y) * (size_t)sc->whole.w + (w.x - sc->whole.x);
        for (int x = 0; x < w.w; ++x) bits[(size_t)y * (size_t)w.w + (size_t)x] &= in[x];
    }
    if (ok && !settled && !contains(n->bounds, frame_box(w))) {
        const Box b = intersect(n->bounds, frame_box(w));
        outline.n = 0;
        memset(sc->other, 0, size * sizeof *sc->other);
        ok = rectangle(&outline, b.x0 - w.x, b.y0 - w.y, b.x1 - b.x0, b.y1 - b.y0) &&
             mark_coverage(sc->other, w.w, w.h, view_path(&outline), IDENTITY, false);
        for (size_t i = 0; ok && i < size; ++i) bits[i] &= sc->other[i];
    }
    clear_path(&outline);
    if (!ok || !settled) {
        if (ok) cover_samples(cover, bits);
        return ok;
    }
    for (int y = 0, i = 0; y < w.h; ++y) {
        float *share = cover->share + (size_t)y * (size_t)cover->stride;
        for (; i < cover->end[y]; ++i)
            for (int x = cover->run[i].from; cover->run[i].full && x < cover->run[i].to; ++x) share[x] = 1;
        for (int x = 0; x < w.w; ++x)
            share[x] *= (float)__builtin_popcountll(bits[(size_t)y * (size_t)w.w + (size_t)x]) * (1.f / 64);
    }
    cover_rows(cover);
    return true;
}

// Pictures and shadings have just the pixels of a window, and covers begin and end with whole LANES.
static bool mark_source(Mark *m, Scratch *sc, Window w)
{
    const Node *n = m->node;
    m->from = w;
    m->stride = (size_t)w.w;
    if (n->whole) {
        m->stride = (size_t)n->win.w;
        m->tile = n->whole + (size_t)(w.y - n->win.y) * m->stride + (w.x - n->win.x);
        return true;
    }
    if (n->shade) {
        if (sc->tiles < area(w)) {
            mem_free(sc->tile);
            sc->tile = mem_new(area(w), sizeof *sc->tile);
            sc->tiles = sc->tile ? area(w) : 0;
            if (!sc->tile) return false;
        }
        m->tile = sc->tile;
        return shade_strip_paint(n->shade, sc->tile, sc->slot, w.x, w.y, w.w, w.h);
    }
    if (n->draw->kind == IMAGE) return picture_source(m, sc, w);
    w = aligned(w);
    if (n->outline && !n->clips)
        return settled_cover(sc->job->outlines, n->outline - 1, sc->slot, w.x, w.y, w.w, w.h, &sc->cover);
    if (!cover_begin(&sc->cover, w.w, w.h)) return false;
    if (n->clips) return clipped_cover(n, sc, w);
    cover_box(&sc->cover, n->bounds, w.x, w.y);
    return true;
}

// How much of some pixels of a row is a colour's, and in blocks that of those where it is all alike.
static void share_row(const Scratch *sc, Window w, Stretch s, float *out)
{
    const Cover *c = &sc->cover;
    const int row = s.y - w.y, from = s.x - w.x;
    if (s.blocks) {
        for (int i = 0; i < s.n; ++i) out[i] = 1;
        return;
    }
    const float *share = c->share + (size_t)row * (size_t)c->stride;
    memset(out, 0, (size_t)s.n * sizeof *out);
    for (int i = row ? c->end[row - 1] : 0; i < c->end[row]; ++i) {
        const Run r = c->run[i];
        for (int x = most(r.from, from); x < least(r.to, from + s.n); ++x) out[x - from] = r.full ? 1 : share[x];
    }
}

// How much of each pixel of a row lies in a box.
static void box_row(Box b, int x0, int y, int n, float *out)
{
    const double high = fmax(0, fmin(b.y1, y + 1.) - fmax(b.y0, y));
    for (int i = 0; i < n; ++i) out[i] = (float)(high * fmax(0, fmin(b.x1, x0 + i + 1.) - fmax(b.x0, x0 + i)));
}

// What a picture, a gradient or a pattern paints of a row, and how much of each pixel is the mark's.
static void source_row(const Mark *m, const Row *line, int x, int y, int n)
{
    const Node *node = m->node;
    const int from = least(n, most(0, m->from.x - x)), to = most(from, least(n, m->from.x + m->from.w - x));
    const size_t at = (size_t)(y - m->from.y) * m->stride + (size_t)(x + from - m->from.x);
    float *restrict r = line->ink.v[0], *restrict g = line->ink.v[1], *restrict b = line->ink.v[2],
          *restrict a = line->ink.v[3], *restrict shape = line->shape;
    for (int k = 0; k <= CHANNELS; ++k) {
        float *v = k < CHANNELS ? line->ink.v[k] : shape;
        memset(v, 0, (size_t)from * sizeof *v);
        memset(v + to, 0, (size_t)(n - to) * sizeof *v);
    }
    if (m->tile) {
        const BlendPixel *s = m->tile + at;
        for (int i = from; i < to; ++i, ++s) {
            r[i] = s->r;
            g[i] = s->g;
            b[i] = s->b;
            a[i] = shape[i] = s->a;
        }
        if (node->draw->kind == IMAGE && !node->stencil) box_row(node->bounds, x, y, n, shape);
        return;
    }
    const Byte *p = m->black + 3 * at, *q = m->white ? m->white + 3 * at : NULL;
    box_row(node->bounds, x, y, n, shape);
    for (int i = from; i < to; ++i, p += 3) {
        float seen = shape[i];
        if (q && seen > 0) {
            seen = opacity(p, q + 3 * (i - from));
            if (node->stencil) shape[i] = seen;
        }
        r[i] = fminf(seen, p[0] * (1 / 255.f));
        g[i] = fminf(seen, p[1] * (1 / 255.f));
        b[i] = fminf(seen, p[2] * (1 / 255.f));
        a[i] = seen;
    }
}

// ---- Soft masks ----------------------------------------------------------

static inline float unit(float v) { return v < 0 ? 0 : v > 1 ? 1 : v; }

static inline float mask_input(const Mask *m, BlendPixel p)
{ return unit(m->alpha ? p.a : luminance(p) + (1 - p.a) * luminance(m->background)); }

static float mask_value(const Mask *m, BlendPixel p)
{
    const float v = mask_input(m, p);
    return m->transfer ? unit((float)transfer_value(m->transfer, v)) : v;
}

// Where a mask has been painted, what it lets through of some pixels.
static bool light_row(Scratch *sc, const Mask *mask, Planes p, int n, float *restrict out)
{
    const float *restrict r = p.v[0], *restrict g = p.v[1], *restrict b = p.v[2], *restrict a = p.v[3];
    const float ground = luminance(mask->background);
    if (mask->alpha)
        for (int i = 0; i < n; ++i) out[i] = unit(a[i]);
    else
        for (int i = 0; i < n; ++i) out[i] = unit(.3f * r[i] + .59f * g[i] + .11f * b[i] + (1 - a[i]) * ground);
    if (!mask->transfer) return true;
    if (!mask->calculator) {
        float last = -1, made = 0;
        for (int i = 0; i < n; ++i) {
            if (out[i] != last) made = unit((float)transfer_value(mask->transfer, last = out[i]));
            out[i] = made;
        }
        return true;
    }
    Registers **bank = sc->bank + mask->bank;
    if (!*bank && !(*bank = registers_new(mask->calculator))) return false;
    double in[FUNC_LANES], v[FUNC_LANES];
    for (int i = 0, m; i < n; i += m) {
        m = least(n - i, FUNC_LANES);
        for (int j = 0; j < m; ++j) in[j] = out[i + j];
        if (!evaluate_n(mask->calculator, *bank, (const double *[]){in}, m, v, 1)) return false;
        for (int j = 0; j < m; ++j) out[i + j] = unit((float)v[j]);
    }
    return true;
}

static bool compose(Scratch *sc, Level *dst, const Sequence *seq, Window w, int depth);

// What the mask of a mark lets through in a window, or a level without a window if it is the same everywhere. A mask
// that others have too is painted for all of the strip.
static Level *light_of(Scratch *sc, const Mask *mask, Window w, int depth)
{
    static Level none = {.stride = 0};
    const StripJob *job = sc->job;
    const Window strip = {job->marks.x, (job->first + sc->strip) * job->rows, job->marks.w, job->rows},
                 all = mask->users > 1 ? strip : w, there = {mask->active.x, all.y, mask->active.w, all.h};
    if (!common(w, mask->active).w) return &none;
    const Window wanted = common(w, there), seen = common(all, there);
    for (Light *l = sc->light; l < sc->light + LIGHTS; ++l) {
        const Window both = common(wanted, l->level.win);
        if (l->mask == mask && l->strip == sc->strip && both.w == wanted.w && both.h == w.h) return &l->level;
    }
    const int left = block_start(seen.x), right = block_start(seen.x + seen.w - 1) + WIDE;
    const Window win = {left, seen.y, right - left, seen.h};
    Level l = {.gray = mask->gray};
    if (!mask->isolated) l.background = mask->background;
    if (!line_ready(sc, win.w) || !level_begin(sc->room + depth, &l, win, COLORS | OPACITY) ||
        !compose(sc, &l, &mask->marks, win, depth + 1))
        return NULL;
    Light *to = sc->light + sc->next_light;
    sc->next_light = (sc->next_light + 1) % LIGHTS;
    to->mask = NULL;
    to->level = (Level){0};
    if (!level_begin(&to->room, &to->level, win, 1)) return NULL;
    // All blocks at once, and rows where their pixels are not alike.
    const ptrdiff_t first = block_place(&l, left);
    if (!light_row(sc, mask, shifted(l.all, first), l.stride / WIDE, to->level.all.v[0] + first)) return NULL;
    for (int x = left; x < right; x += WIDE) {
        const bool apart = *state_at(&l, x) == VARIED;
        *state_at(&to->level, x) = apart ? VARIED : ALIKE;
        for (int y = win.y; apart && y < win.y + win.h; ++y)
            if (!light_row(sc, mask, level_row(&l, x, y), WIDE, level_row(&to->level, x, y).v[0])) return NULL;
    }
    to->mask = mask;
    to->strip = sc->strip;
    return &to->level;
}

// The same for some pixels, in place or in a row of the caller.
static const float *lit(const Mark *m, Stretch s, float *row)
{
    Level *l = m->light;
    const float outside = m->node->mask->outside;
    const int wide = s.blocks ? WIDE : 1, left = l->win.x, right = left + l->win.w;
    if (l->win.w && s.x >= left && s.x + s.n * wide <= right) {
        if (!s.blocks) spread(l, s.x, s.x + s.n, false);
        return l->all.v[0] + place_of(l, s);
    }
    for (int i = 0, n; i < s.n; i += n) {
        const int x = s.x + i * wide;
        const bool in = x >= left && x < right;
        n = in ? least(s.n - i, (right - x) / wide) : x < left ? least(s.n - i, (left - x + wide - 1) / wide) : s.n - i;
        const Stretch part = {x, s.y, n, s.blocks};
        if (in && !s.blocks) spread(l, x, x + n, false);
        if (in) memcpy(row + i, l->all.v[0] + place_of(l, part), (size_t)n * sizeof *row);
        else
            for (int j = i; j < i + n; ++j) row[j] = outside;
    }
    return row;
}

// ---- Putting a mark on what lies below it --------------------------------

static void gray_row(Planes p, int n)
{
    float *restrict r = p.v[0], *restrict g = p.v[1], *restrict b = p.v[2];
    for (int i = 0; i < n; ++i) r[i] = g[i] = b[i] = .3f * r[i] + .59f * g[i] + .11f * b[i];
}

static inline float within(float v, float a) { return v < 0 ? 0 : v > a ? a : v; }

// What a group has painted on something, without that (11.4.8).
static void group_row(const Level *l, Stretch s, Planes out)
{
    const Level *below = l->initial;
    const Planes p = shifted(l->all, place_of(l, s)), q = below ? shifted(below->all, place_of(below, s)) : p;
    const float *restrict own = l->own + place_of(l, s);
    const float back[] = {l->background.r, l->background.g, l->background.b};
    for (int k = 0; k < 3; ++k) {
        const float *restrict v = p.v[k], *restrict g = q.v[k];
        float *restrict to = out.v[k];
        for (int i = 0; i < s.n; ++i) to[i] = within(v[i] + (below ? g[i] : back[k]) * (own[i] - 1), own[i]);
    }
    memcpy(out.v[3], own, (size_t)s.n * sizeof *own);
}

// At an edge of a cropped group all marks are known to be confined to
// the same subrectangle. Store colors conditional on being inside it.
// For example, two opaque fills of half a pixel under the same clip
// should still cover half the pixel. Conversion between the two areas
// happens after removing any initial backdrop, including for knockouts.
// What was counted in samples is a part of the samples of its clip.
static inline double portion(const Level *l, int x, int y, bool counted)
{
    const Box b = l->domain;
    if (l->held) return (counted ? l->samples : l->held)[pixel_place(l, x, y)];
    if (!l->fractional || (x >= b.x0 && x + 1 <= b.x1 && y >= b.y0 && y + 1 <= b.y1)) return 1;
    return (fmin(b.x1, x + 1) - fmax(b.x0, x)) * (fmin(b.y1, y + 1) - fmax(b.y0, y));
}
static void fit_row(const Level *dst, const Level *src, Stretch s, const Planes *ink, float *shape, bool counted)
{
    bool all = false;
    int edge[4], n = 0;
    for (int k = 0; k < 2; ++k) {
        const Level *l = k ? src : dst;
        if (!l->fractional) continue;
        all = all || l->held || s.y < l->domain.y0 || s.y + 1 > l->domain.y1;
        edge[n++] = (int)floor(l->domain.x0) - s.x;
        edge[n++] = (int)ceil(l->domain.x1) - 1 - s.x;
    }
    for (int i = 0; i < (all ? s.n : n); ++i) {
        const int x = all ? i : edge[i];
        bool done = x < 0 || x >= s.n;
        for (int k = 0; k < i && !all; ++k) done = done || edge[k] == x;
        if (done || !(shape[x] > 0)) continue;
        const double outer = portion(dst, s.x + x, s.y, counted), inner = portion(src, s.x + x, s.y, counted);
        if (inner == outer) continue;
        // Rasterized coverage can exceed the geometric extent by a rounding unit. Keep it at most 1.
        const float f = outer > 0 && inner > 0 ? (float)fmin(inner / outer, 1. / shape[x]) : 0;
        for (int c = 0; ink && c < CHANNELS; ++c) ink->v[c][x] *= f;
        shape[x] *= f;
    }
}

// A mark of a knockout group has been painted on what the group began with. Where it is, it takes the place of
// those before it.
static void knock_row(const Level *dst, Stretch s, Planes mark, const float *restrict shape)
{
    const Level *below = dst->initial;
    const Planes to = shifted(dst->all, place_of(dst, s)),
                 from = below ? shifted(below->all, place_of(below, s)) : (Planes){{0}};
    const BlendPixel c = dst->background;
    const float back[CHANNELS] = {c.r, c.g, c.b, below ? 1 : c.a};
    for (int k = 0; k < CHANNELS; ++k) {
        float *restrict q = to.v[k];
        const float *restrict v = mark.v[k], *restrict g = from.v[k], b = back[k];
        if (g)
            for (int i = 0; i < s.n; ++i) q[i] += v[i] - g[i] + shape[i] * (g[i] - q[i]);
        else
            for (int i = 0; i < s.n; ++i) q[i] += v[i] - b + shape[i] * (b - q[i]);
    }
}

// What a group has painted in a row, without what lay below it.
static void painted_row(const Level *l, bool gray, Stretch s, const Row *line, bool shaped)
{
    if (l->own) group_row(l, s, line->ink);
    else copy_row(line->ink, shifted(l->all, place_of(l, s)), s.n);
    if (shaped)
        memcpy(line->shape, l->shape ? l->shape + place_of(l, s) : line->ink.v[3], (size_t)s.n * sizeof(float));
    if (gray && !l->gray) gray_row(line->ink, s.n);
}

// What is asked of a mark: whether its parts of pixels have to be fitted to those of a cropped group,
// and how much of each pixel is its own.
typedef struct {
    bool fit, shape, stated;  // stated: it has one colour
    BlendPixel color;
    float alpha;
} Demand;

// What a colour has in each block, as its cover says.
static void cover_ways(const Scratch *sc, Window w, int blocks)
{
    const Cover *c = &sc->cover;
    const int left = w.x - block_start(w.x);
    // In how many more rows than in the block before there is something, or all of it is covered.
    int *some = sc->counts, *full = some + blocks + 1;
    memset(some, 0, 2 * ((size_t)blocks + 1) * sizeof *some);
    for (int i = 0; i < c->end[w.h - 1]; ++i) {
        const Run r = c->run[i];
        const int from = r.from ? (left + r.from + WIDE - 1) / WIDE : 0,
                  to = r.to >= w.w ? blocks : (left + r.to) / WIDE;
        ++some[(left + r.from) / WIDE];
        --some[(left + r.to - 1) / WIDE + 1];
        if (!r.full || from >= to) continue;
        ++full[from];
        --full[to];
    }
    for (int b = 0, s = 0, f = 0; b < blocks; ++b) {
        s += some[b];
        f += full[b];
        sc->way[b] = !s ? UNTOUCHED : f == w.h ? ALIKE : VARIED;
    }
}

// Whether a cropped group has all of the pixels in the part of a block that belongs to its window.
static inline bool inside(const Level *l, Box b)
{ return !l->fractional || (l->held ? l->held[block_place(l, (int)b.x0)] > 0 : contains(l->domain, b)); }

// What a mark has in each block of a window. With ALIKE the pixels below stay alike, too. Returns whether there are
// such blocks.
static bool find_ways(Mark *m, const Scratch *sc, Window w, const Demand *d)
{
    Level *dst = m->under, *src = m->layer.stride ? &m->layer : NULL, *below = dst->initial, *light = m->light;
    const int first = block_start(w.x), blocks = (w.x + w.w - first + WIDE - 1) / WIDE, end = dst->win.x + dst->win.w;
    const bool tall = w.y == dst->win.y && w.h == dst->win.h,
               solid = m->node->ink.mode == NORMAL && d->alpha == 1 && !light;
    bool any = false;
    memset(sc->way + blocks, UNTOUCHED, LANES);
    if (d->stated) cover_ways(sc, w, blocks);
    else if (src) memcpy(sc->way, state_at(src, first), (size_t)blocks);
    else memset(sc->way, VARIED, (size_t)blocks);
    for (int b = 0; b < blocks; ++b) {
        Byte *way = sc->way + b;
        const int x = first + b * WIDE, from = most(x, dst->win.x), to = least(x + WIDE, end);
        const Box all = {from, w.y, to, w.y + w.h};
        if (!(*way & ALIKE)) continue;
        *way = VARIED;
        if (!tall || w.x > from || w.x + w.w < to || !inside(dst, all) || (src && !inside(src, all))) continue;
        if (light && x >= light->win.x && x < light->win.x + light->win.w && !(*state_at(light, x) & ALIKE)) continue;
        if (below && !*state_at(below, x)) begin_block(below, x);
        if (below && !(*state_at(below, x) & ALIKE)) continue;
        // Some take the place of all that was there.
        Byte *under = state_at(dst, x);
        const float *full = !src ? NULL : dst->knockout ? src->shape : src->own ? src->own : src->all.v[3];
        const bool instead = (dst->knockout || solid) && (!full || full[block_place(src, x)] >= 1);
        if (!*under && !instead) begin_block(dst, x);
        if (!(*under & ALIKE) && !instead) continue;
        *under = *way = ALIKE;
        any = true;
    }
    return any;
}

static void put_row(const Mark *m, Scratch *sc, Window w, Stretch s, const Demand *d)
{
    const Node *node = m->node;
    Level *dst = m->under;
    const Level *src = m->layer.stride ? &m->layer : NULL;
    const Row *line = &sc->line;
    const Planes ink = line->ink;
    const int n = s.n;
    float *restrict shape = line->shape, *restrict part = line->part;
    if (src) painted_row(src, dst->gray, s, line, d->shape);
    else if (d->stated) share_row(sc, w, s, shape);
    else source_row(m, line, s.x, s.y, n);
    if (dst->gray && !d->stated && !src) gray_row(ink, n);
    const bool counted = dst->held && (src ? src->held != NULL : d->stated && node->clips);
    if (d->fit && !s.blocks) fit_row(dst, &m->layer, s, d->stated ? NULL : &ink, shape, counted);
    const float *seen = m->light ? lit(m, s, part) : NULL;
    if (s.blocks) {
        // Those in between are left as they are.
        const Byte *way = sc->way + (s.x - block_start(w.x)) / WIDE;
        for (int i = 0; i < n; ++i) part[i] = way[i] == ALIKE ? seen ? seen[i] : 1 : 0;
        for (int i = 0; d->shape && i < n; ++i) shape[i] = way[i] == ALIKE ? shape[i] : 0;
        seen = part;
    } else if (d->stated) {
        for (int i = 0; i < n; ++i) part[i] = seen ? seen[i] * shape[i] : shape[i];
        seen = part;
    }
    const ptrdiff_t at = place_of(dst, s);
    Planes on = shifted(dst->all, at);
    if (dst->knockout) {
        on = line->ground;
        if (dst->initial) copy_row(on, shifted(dst->initial->all, place_of(dst->initial, s)), n);
        else fill_row(on, dst->background, n);
    }
    if (d->stated) mix_color(node->ink.mode, on, d->color, seen, d->alpha, n);
    else mix_rows(node->ink.mode, on, ink, seen, d->alpha, n);
    if (dst->knockout) knock_row(dst, s, on, shape);
    float *restrict own = dst->own ? dst->own + at : NULL, *restrict all = dst->shape ? dst->shape + at : NULL;
    for (int i = 0; own && i < n; ++i) {
        const float v = d->alpha * (seen ? seen[i] : 1) * (d->stated ? 1 : ink.v[3][i]);
        own[i] = v + (1 - (dst->knockout ? shape[i] : v)) * own[i];
    }
    for (int i = 0; all && i < n; ++i) all[i] = shape[i] + (1 - shape[i]) * all[i];
}

// The rows of a colour if it only matters what is seen in the end. With swap it takes the place of all else.
static void color_rows(const Mark *m, Scratch *sc, Window w, const Demand *d, bool swap)
{
    const Cover *cover = &sc->cover;
    const int first = block_start(w.x);
    const BlendPixel c = d->color, p = {c.r * d->alpha, c.g * d->alpha, c.b * d->alpha, d->alpha};
    float *restrict part = sc->line.part;
    for (int y = 0, i = 0; y < w.h; ++y) {
        const float *share = cover->share + (size_t)y * (size_t)cover->stride - w.x;
        for (; i < cover->end[y]; ++i) {
            const Run r = cover->run[i];
            const int to = w.x + r.to;
            for (int x = w.x + r.from, end; x < to; x = end) {
                const Byte *way = sc->way + (x - first) / WIDE;
                end = block_end(x, to);
                if (*way != VARIED) continue;
                while (end < to && *++way == VARIED) end = block_end(end, to);
                const int n = end - x;
                const float *seen = r.full ? NULL : share + x;
                if (m->light) {
                    const float *lights = lit(m, (Stretch){x, w.y + y, n, false}, part);
                    for (int k = 0; seen && k < n; ++k) part[k] = lights[k] * seen[k];
                    seen = seen ? part : lights;
                }
                const Planes on = level_row(m->under, x, w.y + y);
                if (swap) mix_swap(on, p, seen, n);
                else mix_color(m->node->ink.mode, on, d->color, seen, d->alpha, n);
            }
        }
    }
}

// The same for some columns of a group. If it is even in all their blocks it has the same row again and again.
static void group_rows(const Mark *m, Scratch *sc, Window w, int x, int end, bool even, float alpha)
{
    const Level *src = &m->layer;
    Planes over = sc->line.ink;
    for (int i = x, next; even && i < end; i = next) {
        next = block_end(i, end);
        fill_row(shifted(over, i - x), color_of(src, i), next - i);
    }
    for (int y = w.y; y < w.y + w.h; ++y) {
        const float *seen = m->light ? lit(m, (Stretch){x, y, end - x, false}, sc->line.part) : NULL;
        if (!even) over = level_row(src, x, y);
        mix_rows(m->node->ink.mode, level_row(m->under, x, y), over, seen, alpha, end - x);
    }
}

static void put_mark(Mark *m, Scratch *sc, Window w)
{
    const Node *n = m->node;
    Level *dst = m->under, *src = m->layer.stride ? &m->layer : NULL;
    const bool fit = dst->fractional || m->layer.fractional;
    Demand d = {.fit = fit,
                .shape = fit || dst->knockout || dst->shape,
                .stated = !src && !m->tile && !m->black,
                .color = {(float)n->ink.color.r, (float)n->ink.color.g, (float)n->ink.color.b, 1},
                .alpha = (float)n->ink.alpha};
    if (dst->gray) d.color.r = d.color.g = d.color.b = luminance(d.color);
    const int first = block_start(w.x), stop = w.x + w.w, blocks = (stop - first + WIDE - 1) / WIDE;
    if (find_ways(m, sc, w, &d)) put_row(m, sc, w, (Stretch){first, w.y, lanes(blocks), true}, &d);
    const bool simple = !d.shape && !dst->own,
               swap = dst->knockout && !fit && !dst->own && !dst->shape && !dst->initial && !m->light,
               colored = d.stated && (simple || swap), direct = simple && src && !src->own && (src->gray || !dst->gray);
    for (int x = w.x, end; x < stop; x = end) {
        const Byte *way = sc->way + (x - first) / WIDE;
        end = block_end(x, stop);
        if (*way != VARIED) continue;
        const bool even = direct && *state_at(src, x) & ALIKE;
        while (end < stop && *++way == VARIED && even == (direct && *state_at(src, end) & ALIKE))
            end = block_end(end, stop);
        spread(dst, x, end, true);
        if (direct) {
            group_rows(m, sc, w, x, end, even, d.alpha);
            continue;
        }
        if (colored) continue;
        if (src) spread(src, x, end, false);
        if (src && src->initial) spread(src->initial, x, end, false);
        if (dst->initial) spread(dst->initial, x, end, false);
        for (int y = w.y; y < w.y + w.h; ++y) put_row(m, sc, w, (Stretch){x, y, end - x, false}, &d);
    }
    if (colored) color_rows(m, sc, w, &d, swap);
}

// ---- Strips --------------------------------------------------------------

// The marks of a group are cut together: each of them may cover all that its clips leave of a pixel.
static bool hold(Scratch *sc, Level *l, const Node *group)
{
    const Window w = l->win;
    const int right = w.x + w.w;
    Node all = *group;
    all.bounds = l->domain;
    all.zoom = group->children.first->zoom;
    if (!cover_begin(&sc->cover, w.w, w.h) || !clipped_cover(&all, sc, w)) return false;
    for (int y = w.y; y < w.y + w.h; ++y) {
        float *samples = l->samples + pixel_place(l, w.x, y), *held = l->held + pixel_place(l, w.x, y);
        share_row(sc, w, (Stretch){w.x, y, w.w, false}, samples);
        for (int i = 0; i < w.w; ++i) held[i] = group->outline ? 1 : samples[i];
    }
    cover_end(&sc->cover);
    // Where only one clip cuts a pixel its area is known, too.
    int number = group->outline - 1;
    for (const Clip *c = number < 0 ? NULL : group->clips; c; c = c->parent, ++number) {
        if (!settled_cover(sc->job->outlines, number, sc->slot, w.x, w.y, w.w, w.h, &sc->cover)) return false;
        for (int y = w.y; y < w.y + w.h; ++y) {
            const float *samples = l->samples + pixel_place(l, w.x, y);
            float *held = l->held + pixel_place(l, w.x, y), *restrict part = sc->line.part;
            share_row(sc, w, (Stretch){w.x, y, w.w, false}, part);
            for (int i = 0; i < w.w; ++i)
                if (part[i] < 1) held[i] = held[i] < 1 ? samples[i] : part[i];
        }
        cover_end(&sc->cover);
    }
    for (int x = w.x, end; x < right; x = end) {
        float *whole = l->held + block_place(l, x);
        end = block_end(x, right);
        *whole = 1;
        for (int y = w.y; y < w.y + w.h; ++y)
            for (int i = x; i < end; ++i)
                if (l->held[pixel_place(l, i, y)] < 1 || l->samples[pixel_place(l, i, y)] < 1) *whole = 0;
    }
    return true;
}

static bool compose_group(Scratch *sc, Level *l, const Node *n, Level *dst, Window w, int depth)
{
    const Program *p = n->draw->child;
    const int zoom = n->children.first->zoom / n->zoom;
    if (zoom > 1) w = aligned(common(finer(w, zoom), window(n->children.bounds)));
    l->knockout = p->knockout;
    l->domain = zoom > 1 ? n->children.bounds : n->bounds;
    l->fractional = n->clips || !contains(l->domain, frame_box(window(l->domain)));
    l->gray = dst->gray && !(p->isolated && n->group_rgb);
    // In a stack of normal paints the initial backdrop cancels exactly. Avoid a copy and the
    // loss of precision associated with subtracting it again from very faint colors.
    if (!p->isolated && n->children.dependent) {
        l->initial = dst->knockout ? dst->initial : dst;
        if (!l->initial) l->background = dst->background;
    }
    const unsigned planes = COLORS | OPACITY | (l->initial || l->background.a > 0 ? OWN : 0) |
                            (dst->knockout || dst->shape ? SHAPE : 0) | (n->clips ? HELD : 0);
    return depth < SLOTS && line_ready(sc, w.w) && level_begin(sc->room + depth, l, w, planes) &&
           (!n->clips || hold(sc, l, n)) && compose(sc, l, &n->children, w, depth + 1);
}

// Add up so many neighbours, the first one of which begins a pixel.
static void add_samples(float *restrict to, const float *restrict from, int n, int zoom)
{
    if (zoom == 3)
        for (int k = 0; k < n; ++k) to[k] += from[3 * k] + from[3 * k + 1] + from[3 * k + 2];
    else
        for (int k = 0; k < n * zoom; ++k) to[k / zoom] += from[k];
}

// The mean of the samples of a group for the pixels of a block. Those beyond its window have nothing in them.
static void mean_block(Scratch *sc, Level *l, Level *fine, int zoom, int x, int end)
{
    const float part = 1.f / (float)(zoom * zoom);
    const Window f = fine->win, w = l->win;
    const int from = most(x * zoom, f.x), to = least(end * zoom, f.x + f.w), n = end - x, lead = from - x * zoom;
    const Row *line = &sc->line;
    const bool shaped = fine->fractional || fine->shape, as_is = !fine->own && !shaped;
    bool none = true, alike = as_is && from == x * zoom && to == end * zoom && f.y == w.y * zoom && f.h == w.h * zoom;
    const BlendPixel first = color_of(fine, from);
    for (int u = from; u < to; u = block_end(u, to)) {
        const BlendPixel p = color_of(fine, u);
        none = none && !*state_at(fine, u);
        alike = alike && *state_at(fine, u) & ALIKE && !memcmp(&p, &first, sizeof p);
    }
    if (none || from >= to) return;
    if (alike) {
        fill_row(shifted(l->all, block_place(l, x)), first, 1);
        *state_at(l, x) = ALIKE;
        return;
    }
    spread(l, x, end, true);
    spread(fine, from, to, false);
    for (int y = f.y; y < f.y + f.h; ++y) {
        const Planes on = level_row(l, x, y / zoom);
        const Stretch s = {from, y, to - from, false};
        float *all = l->shape ? l->shape + pixel_place(l, x, y / zoom) : NULL;
        Planes p = level_row(fine, from, y);
        if (!as_is) {
            painted_row(fine, false, s, line, shaped);
            if (fine->fractional) fit_row(l, fine, s, &line->ink, line->shape, false);
            p = line->ink;
        }
        for (int k = 0; k < CHANNELS + (all != NULL); ++k) {
            float row[3 * WIDE] = {0};
            memcpy(row + lead, k < CHANNELS ? p.v[k] : line->shape, (size_t)s.n * sizeof *row);
            add_samples(k < CHANNELS ? on.v[k] : all, row, n, zoom);
        }
        if ((y + 1) % zoom && y + 1 < f.y + f.h) continue;
        for (int k = 0; k < CHANNELS; ++k)
            for (int i = 0; i < n; ++i) on.v[k][i] *= part;
        for (int i = 0; all && i < n; ++i) all[i] *= part;
    }
}

static bool mean_group(Scratch *sc, Level *l, Level *fine, int zoom, Window w, int depth)
{
    const unsigned planes = COLORS | OPACITY | (fine->shape ? SHAPE : 0);
    l->gray = fine->gray;
    if (depth >= SLOTS || !level_begin(sc->room + depth, l, w, planes)) return false;
    for (int x = w.x, end; x < w.x + w.w; x = end) mean_block(sc, l, fine, zoom, x, end = block_end(x, w.x + w.w));
    return true;
}

static bool compose(Scratch *sc, Level *dst, const Sequence *seq, Window w, int depth)
{
    const bool shape = dst->knockout || dst->shape;
    int at = 0;
    for (const Node *n = first_mark(seq, sc->strip, &at); n; n = next_mark(seq, n, sc->strip, &at)) {
        Window seen = common(n->win, w);
        if (n->mask && n->mask->outside == 0 && !shape) seen = common(seen, n->mask->active);
        if (!seen.w) continue;
        Mark m = {.node = n, .under = dst};
        const Window all = aligned(seen);
        const bool group = n->children.first != NULL;
        const int zoom = group ? n->children.first->zoom / n->zoom : 1;
        Level fine = {.stride = 0};
        if (group && !compose_group(sc, zoom > 1 ? &fine : &m.layer, n, dst, all, depth)) return false;
        if (zoom > 1 && !mean_group(sc, &m.layer, &fine, zoom, all, depth + 1)) return false;
        if (n->mask && !(m.light = light_of(sc, n->mask, all, depth + group + (zoom > 1)))) return false;
        // The marks of groups and masks use the same scratch, so a mark itself comes last.
        if (!group && !mark_source(&m, sc, seen)) return false;
        put_mark(&m, sc, all);
        if (!group) cover_end(&sc->cover);
    }
    return true;
}

// The picture so far as each sample of a strip sees it.
static void load_samples(const StripJob *job, Level *l, Window w, const Row *line)
{
    const int zoom = job->zoom;
    spread(l, l->win.x, l->win.x + l->win.w, true);
    for (int y = w.y; y < w.y + w.h; y += zoom) {
        const size_t at = 3 * ((size_t)(y / zoom) * (size_t)job->im->w + (size_t)(w.x / zoom));
        mix_load(line->ink, job->im->data + at, job->black ? job->black->data + at : NULL, w.w / zoom);
        for (int v = 0; v < zoom; ++v) {
            const Planes to = level_row(l, w.x, y + v);
            for (int k = 0; k < CHANNELS; ++k)
                for (int i = 0; to.v[k] && i < w.w; ++i) to.v[k][i] = line->ink.v[k][i / zoom];
        }
    }
}

static Planes mean_row(const StripJob *job, const Level *l, Window w, const Row *line, int y)
{
    const int zoom = job->zoom;
    const float part = 1.f / (float)(zoom * zoom);
    const Planes from = level_row(l, w.x, y);
    Planes to = line->ink;
    for (int k = 0; k < CHANNELS; ++k) {
        if (!from.v[k]) {
            to.v[k] = NULL;
            continue;
        }
        memset(to.v[k], 0, (size_t)(w.w / zoom) * sizeof(float));
        for (int v = 0; v < zoom; ++v)
            for (int i = 0; i < w.w; ++i) to.v[k][i / zoom] += part * from.v[k][v * l->stride + i];
    }
    return to;
}

// The rows of a strip as they were are kept before others take their place, or put back.
static void keep_rows(const StripJob *job, int index, bool back)
{
    const Window w = job->marks;
    const int zoom = job->zoom, top = (job->first + index) * job->rows;
    const size_t bytes = 3 * (size_t)(w.w / zoom), pitch = 3 * (size_t)job->im->w, high = (size_t)(w.h / zoom);
    const Window rows = common(w, (Window){w.x, top, w.w, job->rows});
    for (int k = 0; k <= (job->black != NULL); ++k)
        for (int y = rows.y / zoom; y < (rows.y + rows.h) / zoom; ++y) {
            Byte *now = (k ? job->black : job->im)->data + (size_t)y * pitch + 3 * (size_t)(w.x / zoom),
                 *kept = job->before + ((size_t)k * high + (size_t)(y - w.y / zoom)) * bytes;
            memcpy(back ? now : kept, back ? kept : now, bytes);
        }
}

// A block of a strip goes to the picture, those pixels that it has.
static void store_block(const StripJob *job, const Level *l, Window w, int x)
{
    const int from = most(x, w.x), n = least(block_start(x) + WIDE, w.x + w.w) - from, state = *state_at(l, x);
    const size_t pitch = 3 * (size_t)job->im->w;
    if (state == UNTOUCHED || n <= 0) return;
    size_t at = (size_t)w.y * pitch + 3 * (size_t)from;
    Byte same[2][3 * WIDE];
    if (state & ALIKE) mix_store(shifted(l->all, block_place(l, x)), same[0], same[1], 1);
    for (int i = 3; state & ALIKE && i < 3 * n; ++i)
        for (int k = 0; k < 2; ++k) same[k][i] = same[k][i - 3];
    for (int y = w.y; y < w.y + w.h; ++y, at += pitch) {
        Byte *white = job->im->data + at, *black = job->black ? job->black->data + at : NULL;
        if (state & ALIKE) {
            memcpy(white, same[0], 3 * (size_t)n);
            if (black) memcpy(black, same[1], 3 * (size_t)n);
        } else mix_store(level_row(l, from, y), white, black, n);
    }
}

static void store_strip(const StripJob *job, Level *l, Window w, const Row *line)
{
    const int zoom = job->zoom, stop = l->win.x + l->win.w;
    for (int x = l->win.x; zoom == 1 && x < stop; x = block_end(x, stop)) store_block(job, l, w, x);
    if (zoom == 1) return;
    spread(l, l->win.x, stop, false);
    for (int y = w.y; y < w.y + w.h; y += zoom) {
        const size_t at = 3 * ((size_t)(y / zoom) * (size_t)job->im->w + (size_t)(w.x / zoom));
        mix_store(mean_row(job, l, w, line, y), job->im->data + at, job->black ? job->black->data + at : NULL,
                  w.w / zoom);
    }
}

static bool compose_strip(const StripJob *job, int index, int slot)
{
    Scratch *sc = job->scratch + slot;
    const int zoom = job->zoom, top = (job->first + index) * job->rows;
    const Window all = job->marks, w = common(all, (Window){all.x, top, all.w, job->rows}), wide = aligned(w);
    sc->job = job;
    sc->strip = index;
    sc->slot = slot;
    if (job->page) {
        const Window out = common(job->out, (Window){job->out.x, top / zoom, job->out.w, job->rows / zoom});
        for (int y = out.y; y < out.y + out.h; ++y)
            memset(job->im->data + 3 * ((size_t)y * (size_t)job->im->w + (size_t)out.x), 255, 3 * (size_t)out.w);
    }
    if (!w.w) return true;
    Level l = {.picture = zoom == 1 && !job->page ? job : NULL};
    if (!line_ready(sc, wide.w) || !level_begin(sc->room, &l, wide, COLORS | (job->page || job->black ? OPACITY : 0)))
        return false;
    if (zoom > 1 && !job->page) load_samples(job, &l, w, &sc->line);
    if (!compose(sc, &l, job->seq, wide, 1)) return false;
    if (job->before) {
        keep_rows(job, index, false);
        job->changed[index] = 1;
    }
    store_strip(job, &l, w, &sc->line);
    return true;
}

static bool strip_worker(void *arg, int index, int slot)
{
    const StripJob *job = arg;
    // What is half done takes less time than to begin in another way.
    if (2 * atomic_load(job->ended) < job->strips && pool_weary(job->pool)) return false;
    if (!compose_strip(job, index, slot)) return false;
    atomic_fetch_add(job->ended, 1);
    return true;
}

// ---- Before the strips ---------------------------------------------------

// Paint a mark that no strip can paint alone all at once, as premultiplied pixels.
static bool paint_whole(Plan *plan, Node *n)
{
    const Window w = n->win;
    const int zoom = n->zoom;
    if (!area(w) || (plan->whole += area(w)) > (1u << 24)) return false;
    n->drop_next = plan->drops;
    plan->drops = n;
    if (n->tile) return (n->whole = repeat_layer(file_pool(plan->file), *n->tile, w.x, w.y, w.w, w.h)) != NULL;
    n->whole = mem_zero(area(w), sizeof *n->whole);
    if (!n->whole) return false;
    const Box b = n->bounds;
    Draw d = *n->draw;
    d.ink = (Ink){.alpha = 1, .color = n->ink.color};
    d.clip = n->clips;
    const Placed op = {&d,
                       local(n->ctm, w),
                       local((Matrix){zoom, 0, 0, zoom, 0, 0}, w),
                       {b.x0 - w.x, b.y0 - w.y, b.x1 - w.x, b.y1 - w.y}};
    if (d.kind != IMAGE)
        return n->pattern ? shade_window(plan->file, n->whole, w.w, w.h, &op, n->ink.pattern->shading,
                                         local(*n->pattern, w), true)
                          : shade_window(plan->file, n->whole, w.w, w.h, &op, d.resource, op.ctm, false);
    // The image interface filters into opaque RGB. Against black it gives premultiplied components directly, and
    // the difference from a second pass over white the uncovered fraction.
    Frame black = {.w = w.w, .h = w.h, .data = mem_zero(area(w), 3)},
          white = {.w = w.w, .h = w.h, .data = mem_new(area(w), 3)};
    bool ok = black.data && white.data;
    if (ok) memset(white.data, 255, 3 * area(w));
    ok = ok && image_papers(plan->file, &black, &white, &op, &plan->others);
    for (size_t i = 0; ok && i < area(w); ++i) {
        const Byte *p = black.data + 3 * i;
        const float a = opacity(p, white.data + 3 * i);
        n->whole[i] = (BlendPixel){fminf(a, p[0] / 255.f), fminf(a, p[1] / 255.f), fminf(a, p[2] / 255.f), a};
    }
    mem_free(black.data);
    mem_free(white.data);
    return ok;
}

static bool mask_ready(Plan *plan, Mask *mask)
{
    const Obj source = transfer_calculator(mask->transfer);
    const BlendPixel outside = mask->isolated ? (BlendPixel){0} : mask->background;
    mask->ready = true;
    mask->active = mask->marks.first ? window(mask->marks.bounds) : (Window){0, 0, 0, 0};
    if (!source.kind) {
        mask->outside = mask_value(mask, outside);
        return true;
    }
    if (plan->calculators >= CALCULATORS) return false;
    mask->calculator = function_load_n(plan->file, source, 1, 1);
    mask->bank = plan->calculators++;
    plan->cost += area(mask->active) * ((size_t)function_cost(mask->calculator) + 1);
    if (!mask->calculator || plan->cost > (1u << 29)) return false;
    Registers *bank = registers_new(mask->calculator);
    const double x = mask_input(mask, outside);
    double v;
    const bool ok = bank && evaluate_n(mask->calculator, bank, (const double *[]){&x}, 1, &v, 1);
    registers_drop(bank);
    if (ok) mask->outside = unit((float)v);
    return ok;
}

static bool load_shading(Plan *plan, Node *n)
{
    const int zoom = n->zoom;
    const Obj shading = n->pattern ? n->ink.pattern->shading : n->draw->resource;
    Draw alone = *n->draw;
    alone.ink = (Ink){.alpha = 1};
    alone.clip = n->clips;
    const Placed op = {&alone, n->ctm, (Matrix){zoom, 0, 0, zoom, 0, 0}, n->bounds};
    if (n->win.x >= 0 && n->win.y >= 0)
        n->shade = shade_strip_prepare(plan->file, &plan->arena, &op, shading, n->pattern ? *n->pattern : n->ctm,
                                       n->pattern != NULL, n->win.x + n->win.w, n->win.y + n->win.h, plan->shades);
    if (!n->shade) return paint_whole(plan, n);
    n->drop_next = plan->drops;
    plan->drops = n;
    return true;
}

// No strip should have to look at all marks of others. Not worth its while for a few, or if most touch most strips.
static bool list_marks(Plan *plan, Sequence *seq, const StripJob *job)
{
    const int strips = job->strips, fine = seq->first ? seq->first->zoom / job->zoom : 1, rows = job->rows * fine;
    const Window seen = finer(job->marks, fine);
    size_t all = 0;
    if (seq->n < 32) return true;
    int *begin = take(&plan->arena, (size_t)strips + 2, sizeof *begin);
    if (!begin) return false;
    memset(begin, 0, ((size_t)strips + 2) * sizeof *begin);
    for (int pass = 0; pass < 2; ++pass) {
        for (Node *n = seq->first; n; n = n->next) {
            const Window w = common(n->win, seen);
            if (!w.w) continue;
            const int from = w.y / rows - job->first, to = (w.y + w.h - 1) / rows - job->first;
            for (int k = from; k <= to; ++k)
                if (pass) seq->list[begin[k + 1]++] = n;
                else ++begin[k + 2];
            all += (size_t)(to - from + 1);
        }
        if (pass) break;
        if (all > (size_t)seq->n * (size_t)strips / 4 || !(seq->list = take(&plan->arena, all + 1, sizeof *seq->list)))
            return true;
        for (int k = 2; k <= strips; ++k) begin[k] += begin[k - 1];
    }
    seq->begin = begin;
    return true;
}

// The clips of a group have outlines, one after the other, if they are few and no long ones.
static void list_clips(Plan *plan, Node *group)
{
    enum { MOST = 4, LONG = 4096 };
    int n = 0;
    for (const Clip *c = group->clips; c; c = c->parent) n = c->path.n > LONG ? MOST + 1 : n + 1;
    if (!n || n > MOST) return;
    group->outline = plan->outlines + 1;
    plan->outlines += n;
}

// Each strip needs the outline of a line within clips that are no boxes. If that is long, or has dashes, it is laid
// out once for all strips.
static bool lay_line(Plan *plan, Node *n)
{
    enum { SHORT = 64, MOST = 1 << 20 };
    const Draw *d = n->draw;
    if (d->pen.dash) {
        Dashes *laid = take(&plan->arena, 1, sizeof *laid);
        if (laid && lay_dashes(laid, &plan->arena, d->path, n->ctm, d->pen, .01)) n->dashes = laid;
        return laid != NULL;
    }
    if (d->path.n <= SHORT || plan->borders > MOST) return true;
    Builder b = {0};
    const bool ok = stroke_outline(&b, d->path, n->ctm, d->pen, .01) && freeze(&b, &plan->arena, &n->border);
    plan->borders += (size_t)b.n;
    clear_path(&b);
    return ok;
}

// What nobody asks a mask for need not be there. That counts for marks that are painted all at once.
static void cut_windows(Sequence *seq, Window seen)
{
    for (Node *n = seq->first; n; n = n->next) {
        n->win = common(n->win, finer(seen, n->zoom));
        cut_windows(&n->children, seen);
    }
}

// What the threads cannot do for themselves: whatever reads the file.
static bool load_marks(Plan *plan, Sequence *seq, const StripJob *job, int depth, bool gray)
{
    if (depth >= SLOTS || !list_marks(plan, seq, job)) return false;
    for (Node *n = seq->first; n; n = n->next) {
        const Draw *d = n->draw;
        const bool shaded = n->pattern || d->kind == SHADING;
        if (!n->win.w) continue;
        if (n->children.first) {
            if (gray && d->child->isolated)
                n->group_rgb = name(get(plan->file, get(plan->file, d->child->object, "Group"), "CS"), "DeviceRGB");
            list_clips(plan, n);
            if (!load_marks(plan, &n->children, job, depth + 1, gray)) return false;
        } else if (n->tile) {
            if (!paint_whole(plan, n)) return false;
        } else if (d->kind == IMAGE) {
            const Placed at = {d, n->ctm, IDENTITY, n->bounds};
            n->plane = image_prepare_plane(plan->file, &at, &plan->images, &n->plane_opaque);
            if (!n->plane && !paint_whole(plan, n)) return false;
        } else if (shaded && !load_shading(plan, n)) return false;
        const bool whole = !n->clips || dash_unseen(&(Placed){d, n->ctm, IDENTITY, n->bounds});
        if ((d->kind == FILL || d->kind == STROKE) && whole && !n->tile && !n->shade && !n->whole && !n->rectangle)
            n->outline = ++plan->outlines;
        else if (d->kind == STROKE && !n->tile && !n->shade && !n->whole && !lay_line(plan, n)) return false;
        Mask *mask = n->mask;
        if (!mask || mask->ready) continue;
        cut_windows(&mask->marks, window(mask->seen));
        const int below = depth + 1 + 2 * (n->children.first != NULL);
        if (!mask_ready(plan, mask) || !load_marks(plan, &mask->marks, job, below, mask->gray)) return false;
    }
    return true;
}

// Their bounds hold what boxes leave.
static bool list_outlines(Plan *plan, const Sequence *seq, Placed *ops)
{
    for (const Node *n = seq->first; n; n = n->next) {
        const Draw *d = n->draw;
        int number = n->outline - 1;
        for (const Clip *c = number >= 0 && n->children.first ? n->clips : NULL; c; c = c->parent) {
            const int zoom = n->children.first->zoom;
            Draw *area = take(&plan->arena, 1, sizeof *area);
            if (!area) return false;
            *area = (Draw){.kind = FILL, .path = c->path, .even = c->even};
            const Box b = zoom > n->zoom ? n->children.bounds : n->bounds;
            ops[number++] = (Placed){area, concat((Matrix){zoom, 0, 0, zoom, 0, 0}, c->ctm), IDENTITY, b};
        }
        if (n->children.first) {
            if (!list_outlines(plan, &n->children, ops)) return false;
            continue;
        }
        if (n->outline && d->clip) {
            Draw *open = take(&plan->arena, 1, sizeof *open);
            if (!open) return false;
            *open = *d;
            open->clip = NULL;
            d = open;
        }
        if (n->outline) ops[number] = (Placed){d, n->ctm, IDENTITY, n->bounds};
    }
    return true;
}

void strips_drop(Plan *plan)
{
    for (Mask *m = plan->masks; m; m = m->next) function_drop(m->calculator);
    for (Node *n = plan->drops; n; n = n->drop_next) {
        shade_strip_drop(n->shade);
        mem_free(n->whole);
    }
    image_cache_drop(plan->images);
    image_cache_drop(plan->others);
    reset(&plan->arena);
}

static void scratch_drop(Scratch *sc)
{
    for (int i = 0; i < SLOTS; ++i) mem_free(sc->room[i].v);
    for (int i = 0; i < LIGHTS; ++i) mem_free(sc->light[i].room.v);
    for (int i = 0; i < CALCULATORS; ++i) registers_drop(sc->bank[i]);
    mem_free(sc->line.ink.v[0]);
    mem_free(sc->black);
    mem_free(sc->white);
    mem_free(sc->tile);
    mem_free(sc->bits);
    mem_free(sc->other);
    mem_free(sc->inside);
    cover_free(&sc->cover);
}

bool strips_compose(Plan *plan, Frame *im, Frame *black, Sequence *seq, Window marks, Window out, int zoom, bool page)
{
    const Window all = page ? (Window){out.x * zoom, out.y * zoom, out.w * zoom, out.h * zoom} : marks;
    if (!all.w || !all.h) return true;
    const int rows = plan->finest <= 1 && (zoom > 1 || all.w <= 512) ? MOST_ROWS : FEW_ROWS, first = all.y / rows;
    const size_t work = plan->load.visits + 64 * (size_t)plan->calls + (page ? area(all) : 0);
    Pool *pool = work < 1 << 16 ? NULL : file_pool(plan->file);
    const int threads = pool ? pool_threads(pool) : 1;
    atomic_int ended = 0;
    StripJob job = {.pool = file_pool(plan->file),
                    .ended = &ended,
                    .seq = seq,
                    .im = im,
                    .black = black,
                    .marks = marks,
                    .out = out,
                    .zoom = zoom,
                    .rows = rows,
                    .first = first,
                    .strips = (all.y + all.h - 1) / rows - first + 1,
                    .page = page};
    bool ok = load_marks(plan, seq, &job, 1, false);
    Placed *ops = NULL;
    if (ok && plan->outlines) {
        ops = take(&plan->arena, (size_t)plan->outlines, sizeof *ops);
        ok = ops && list_outlines(plan, seq, ops);
        for (const Mask *m = plan->masks; ok && m; m = m->next) ok = list_outlines(plan, &m->marks, ops);
        const int finest = plan->finest > zoom ? plan->finest : zoom;
        if (ok) job.outlines = settled_new(pool, ops, plan->outlines, im->w * finest);
        ok = job.outlines != NULL;
    }
    job.scratch = mem_zero((size_t)threads, sizeof *job.scratch);
    ok = ok && job.scratch;
    if (ok && !page) {
        job.before = mem_new(area(marks) / ((size_t)zoom * (size_t)zoom) * (black ? 2 : 1), 3);
        job.changed = mem_zero((size_t)job.strips, 1);
        ok = job.before && job.changed;
    }
    if (ok) {
        ok = parallel(pool, job.strips, strip_worker, &job);
        for (int i = 0; !ok && job.changed && i < job.strips; ++i)
            if (job.changed[i]) keep_rows(&job, i, true);
    }
    mem_free(job.before);
    mem_free(job.changed);
    settled_drop(job.outlines);
    for (int i = 0; job.scratch && i < threads; ++i) scratch_drop(job.scratch + i);
    mem_free(job.scratch);
    return ok;
}
