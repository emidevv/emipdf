// SPDX-License-Identifier: AGPL-3.0-or-later
#include "album.h"
#include "image.h"
#include "mark.h"
#include "press.h"
#include <string.h>

enum {
    ROUND = 512,      // pictures at most
    AHEAD = 1 << 14,  // marks that are looked at for them
    BUCKETS = 1 << 12,
    SEEN = 1024,
    SMALL = 1 << 20  // pixels of a picture that is made beside others
};
static const size_t KEPT = (size_t)64 << 20;  // bytes of all that is kept, and of a round

// What is seen: a picture, where it lies from the first pixel on, how many
// pixels there are, and the colour of a stencil. There are no gaps in it.
typedef struct {
    const Byte *picture;
    double place[6], ink[3];
    int id, generation, w, h;
} Key;
typedef struct Print {
    struct Print *next, *older, *newer;  // next in the bucket; and by the last use
    Key key;
    uint64_t hash;
    size_t bytes;
    int users;
    bool made;
    Cutout cutout;
} Print;
typedef struct {
    const File *file;
    Print *bucket[BUCKETS], *oldest, *newest;
    size_t bytes;
    uint64_t seen[SEEN];
} Shelf;

// A picture in the list.
typedef struct {
    int at, x, y;      // which mark, and its first pixel
    int twin;          // the next one to be made of the same samples, or -1
    bool odd;          // under a clip that is no box
    bool whole, soft;  // nothing of the page is seen through it, or through its soft mask
    uint64_t hash;
    double work, alone;       // how long it takes, and with all threads
    const DecodedImage *img;  // if it is decoded already
    const DecodedMask *mask;
    Print *print;
    Byte *cover;
    Key key;
} Item;
struct Album {
    Item *v;
    int n, room, now, end;
    Shelf *shelf;
};

static uint64_t hash(const Key *k)
{
    uint64_t v[sizeof *k / 8], h = 0;
    memcpy(v, k, sizeof v);
    // The address comes first and stays out: which pictures share a place in what was
    // seen would change from run to run.
    for (size_t i = 1; i < sizeof v / sizeof *v; ++i) {
        h = (h ^ v[i]) * UINT64_C(0x9e3779b97f4a7c15);
        h ^= h >> 29;
    }
    return h | 1;
}

static Print **bucket(Shelf *s, uint64_t hash)
{
    return s->bucket + (hash >> 52);
}

static void put_last(Shelf *s, Print *p)
{
    p->older = s->newest;
    p->newer = NULL;
    *(s->newest ? &s->newest->newer : &s->oldest) = p;
    s->newest = p;
}

static void take_out(Shelf *s, Print *p)
{
    *(p->older ? &p->older->newer : &s->oldest) = p->newer;
    *(p->newer ? &p->newer->older : &s->newest) = p->older;
}

static void discard_print(Shelf *s, Print *p)
{
    Print **at = bucket(s, p->hash);
    while (*at != p) at = &(*at)->next;
    *at = p->next;
    take_out(s, p);
    s->bytes -= p->bytes;
    mem_free(p->cutout.rgb);
    mem_free(p->cutout.veil);
    mem_free(p->cutout.mixed);
    mem_free(p);
}

static void clear_shelf(Shelf *s)
{
    while (s->oldest) discard_print(s, s->oldest);
    *s = (Shelf){0};
}

static void drop_shelf(void *p)
{
    clear_shelf(p);
    mem_free(p);
}

static Shelf *shelf(File *file)
{
    Keepsake *keep = pool_keepsake(file_pool(file), KEEP_ALBUM);
    if (!keep) return NULL;
    if (!keep->data) *keep = (Keepsake){mem_zero(1, sizeof(Shelf)), drop_shelf};
    Shelf *s = keep->data;
    if (s && s->file != file) {
        clear_shelf(s);
        s->file = file;
    }
    return s;
}

static Print *find(Shelf *s, const Key *k, uint64_t h)
{
    Print *p = *bucket(s, h);
    while (p && memcmp(&p->key, k, sizeof *k) != 0) p = p->next;
    if (p) {
        take_out(s, p);
        put_last(s, p);
    }
    return p;
}

static Print *add(Shelf *s, const Key *k, uint64_t h)
{
    Print *p = mem_zero(1, sizeof *p);
    if (!p) return NULL;
    p->key = *k;
    p->hash = h;
    p->cutout = (Cutout){.w = k->w, .h = k->h};
    p->next = *bucket(s, h);
    *bucket(s, h) = p;
    put_last(s, p);
    return p;
}

// Whatever has not been used for the longest time goes first.
static void tidy(Shelf *s)
{
    for (Print *p = s->oldest, *newer; p && s->bytes > KEPT; p = newer) {
        newer = p->newer;
        if (!p->users) discard_print(s, p);
    }
}

// Those that were not made are of no use to others.
static void let_go(Shelf *s, Item *p)
{
    if (!--p->print->users && !p->print->made) discard_print(s, p->print);
    p->print = NULL;
}

// A picture that a round does not make is a matter for its turn, wherever it comes again.
static void give_up(Album *a, int i)
{
    const Print *p = a->v[i].print;
    for (int left = p->users; left; ++i) {
        if (a->v[i].print != p) continue;
        let_go(a->shelf, a->v + i);
        --left;
    }
}

static void account(Shelf *s, Print *p)
{
    p->bytes = sizeof *p + (size_t)p->cutout.w * (size_t)p->cutout.h *
                               (p->cutout.veil  ? 4
                                : p->cutout.rgb ? 3
                                                : sizeof(Fine));
    s->bytes += p->bytes;
}

// About how many nanoseconds it takes to decode a picture or its mask, and how
// many of them one thread has to do alone. False if it is not one to be made here.
static bool estimate(File *file, Obj d, double *work, double *alone)
{
    size_t w, h, bytes = 0;
    if (!natural(get(file, d, "Width"), 1u << 16, &w) || !natural(get(file, d, "Height"), 1u << 16, &h) ||
        w * h > 1u << 22)
        return false;
    const Packing codec = picture_codec(file, d);
    if (codec == BY_JPX) return false;
    (void)natural(get(file, d, "Length"), 1u << 30, &bytes);
    const double n = (double)w * (double)h;
    if (codec == BY_DCT) *work += 8 * n;
    else {
        *work += 6 * (double)bytes + 2 * n;
        *alone += 6 * (double)bytes + n;
    }
    return true;
}

static bool few_samples(File *file, Obj d, double area)
{
    size_t w, h;
    return d.kind != DICT || (natural(get(file, d, "Width"), 1u << 16, &w) &&
                              natural(get(file, d, "Height"), 1u << 16, &h) && 4. * (double)w * (double)h <= area);
}

// Whether a picture and its mask have so few samples that to paint them takes no longer than to lay down what was
// painted before. A clip that has to be painted, too, takes longer.
static bool enlarged(File *file, Obj d, const Item *p)
{
    const double area = (double)p->key.w * p->key.h, *m = p->key.place;
    return !p->odd && ((!m[1] && !m[2]) || (!m[0] && !m[3])) && few_samples(file, d, area) &&
           few_samples(file, get(file, d, "SMask"), area) && few_samples(file, get(file, d, "Mask"), area);
}

// Whether a mark is a picture of the kind that is made here, and where it is seen.
static bool suits(File *file, const Frame *im, const Placed *v, int i, int n, Item *item)
{
    const Placed *op = v + i;
    const Draw *d = op->draw;
    const Obj o = d->resource;
    if (d->kind != IMAGE || d->samples || d->cell || d->ink.pattern || d->ink.mask || !(d->ink.alpha > 0) ||
        !o.raw.data)
        return false;
    const Box page = {0, 0, im->w, im->h};
    Box seen;
    int odd = picture_clip(op, &seen);
    if (odd < 0 || !matrix_ok(op->ctm)) return false;
    // Neighbours under one such clip are painted together, in a list of their own.
    if (odd && ((i && v[i - 1].draw->clip == d->clip) || (i + 1 < n && v[i + 1].draw->clip == d->clip))) return false;
    Matrix m = picture_place(op->ctm, page, d);
    if (!(fabs(determinant(m)) > 1e-12) || !(fabs(m.a) + fabs(m.b) + fabs(m.c) + fabs(m.d) < 1e6)) return false;
    const Box all = mapped_box(m, (Box){0, 0, 1, 1});
    seen = intersect(intersect(seen, page), all);
    for (const Clip *c = odd ? d->clip : NULL; c; c = c->parent) {
        Draw inside = {.kind = FILL, .path = c->path, .ink = {.alpha = 1}};
        if (!mark_bounds((Placed){&inside, concat(op->base, c->ctm), op->base, seen}, &seen)) return false;
    }
    if (!nonempty(seen)) return false;
    seen = (Box){floor(seen.x0), floor(seen.y0), ceil(seen.x1), ceil(seen.y1)};
    const bool stencil = word(get(file, o, "ImageMask"), "true");
    const Color ink = stencil ? d->ink.color : (Color){0};
    *item = (Item){.at = i,
                   .x = (int)seen.x0,
                   .y = (int)seen.y0,
                   .twin = -1,
                   .odd = odd > 0,
                   .key = {.picture = o.raw.data,
                           .id = o.id,
                           .generation = o.generation,
                           .place = {m.a + 0., m.b + 0., m.c + 0., m.d + 0., m.e - seen.x0, m.f - seen.y0},
                           .ink = {ink.r + 0., ink.g + 0., ink.b + 0.},
                           .w = (int)(seen.x1 - seen.x0),
                           .h = (int)(seen.y1 - seen.y0)}};
    const bool full = axial(m) && contains(all, seen) && !stencil && !field(o, "Mask").kind &&
                      !field(o, "SMaskInData").kind;
    item->soft = full && field(o, "SMask").kind;
    item->whole = full && !item->soft;
    item->hash = hash(&item->key);
    return (double)item->key.w * item->key.h <= SMALL || !enlarged(file, o, item);
}

static bool draw_cutout(File *file, const Placed *op, const Item *p, const DecodedImage *img, const DecodedMask *mask,
                        Cutout *s)
{
    Draw d = *op->draw;
    d.clip = NULL;
    d.ink.alpha = 1;
    d.ink.mode = NORMAL;
    const double *m = p->key.place;
    Placed at = {&d, {m[0], m[1], m[2], m[3], m[4], m[5]}, IDENTITY, {0, 0, p->key.w, p->key.h}};
    return image_cutout(file, &at, img, mask, s);
}

typedef struct {
    Album *a;
    File *file;
    const Placed *v;
    int task[2 * ROUND];
} Round;

// Either all ways in which a picture is seen, so that it is decoded once, or
// how much of one its clips leave.
static bool work_on(void *arg, int index, int slot)
{
    (void)slot;
    const Round *r = arg;
    Item *v = r->a->v, *p = v + r->task[index] % ROUND;
    if (r->task[index] >= ROUND) {
        p->cover = mem_new((size_t)p->key.w * (size_t)p->key.h, 1);
        if (p->cover && !image_cover(NULL, r->v + p->at, p->x, p->y, p->key.w, p->key.h, p->cover)) {
            mem_free(p->cover);
            p->cover = NULL;
        }
        return true;
    }
    DecodedImage own = {0};
    DecodedMask hole = {0};
    const DecodedImage *img = p->img;
    const DecodedMask *mask = p->mask;
    bool ok = true;
    if (!img && p->twin >= 0) {
        ok = load_decoded_image_direct(r->file, r->v[p->at].draw->resource, &own, &hole);
        allow_copies(&own, &hole);
        img = &own;
        mask = &hole;
    }
    for (;; p = v + p->twin) {
        p->print->made = ok && draw_cutout(r->file, r->v + p->at, p, img, mask, &p->print->cutout);
        if (p->twin < 0) break;
    }
    decoded_image_free(&own);
    decoded_mask_free(&hole);
    return true;
}

static bool grow(Album *a)
{
    int room = a->room ? 4 * a->room : 8;
    Item *v = mem_resize(a->v, (size_t)room, sizeof *v);
    if (!v) return false;
    a->v = v;
    a->room = room;
    return true;
}

// Look for pictures from a mark on. If there is enough to do for several
// threads, those that are not here yet are made side by side.
static void gather(Album *a, File *file, const Frame *im, const Placed *v, int from, int n)
{
    Shelf *s = a->shelf;
    size_t bytes = 0;
    double total = 0;  // of all covers and pictures
    int i = from, order[ROUND], count = 0, covers = 0;
    const int threads = pool_threads(file_pool(file));
    a->n = a->now = 0;
    for (; i < n && i - from < AHEAD && a->n < ROUND && bytes < KEPT; ++i) {
        if (v[i].draw->kind != IMAGE) continue;
        if (a->n == a->room && !grow(a)) break;
        Item *p = a->v + a->n;
        if (!suits(file, im, v, i, n, p)) continue;
        ++a->n;
        const double area = (double)p->key.w * p->key.h;
        p->print = find(s, &p->key, p->hash);
        if (p->print) ++p->print->users;
        else {
            const Obj d = v[i].draw->resource;
            Obj soft = get(file, d, "SMask");
            if (soft.kind != DICT) soft = get(file, d, "Mask");
            p->img = image_kept(file, d, &p->mask);
            p->work = 4 * area;
            if (p->img) p->work += (double)p->img->w * p->img->h;
            else if (!estimate(file, d, &p->work, &p->alone) ||
                     (soft.kind == DICT && !estimate(file, soft, &p->work, &p->alone)))
                continue;
            if (area > SMALL || !(p->print = add(s, &p->key, p->hash))) continue;
            p->alone += (p->work - p->alone) / threads;
            p->print->users = 1;
            bytes += (size_t)area * sizeof(Fine);
            total += p->work;
            int k = count++;
            for (; k && a->v[order[k - 1]].work < p->work; --k) order[k] = order[k - 1];
            order[k] = a->n - 1;
        }
        if (p->odd) {
            ++covers;
            bytes += (size_t)area;
            total += 4 * area;
        }
    }
    a->end = i;
    // A large picture can use all threads by itself. The largest ones are left out
    // if that takes less time than to wait for them.
    int first = 0;
    double before = 0, left = total, least = INFINITY;
    for (int k = 0; k <= count; ++k) {
        const Item *p = k < count ? a->v + order[k] : NULL;
        const double time = before + fmax(p ? p->work : 0, left / threads);
        if (time < least) {
            least = time;
            first = k;
        }
        if (!p) break;
        before += p->alone;
        left -= p->work;
    }
    for (int k = 0; k < first; ++k) {
        total -= a->v[order[k]].work;
        give_up(a, order[k]);
    }
    if (count - first + covers < 2 || total < 1 << 17 || threads < 2) {
        while (first < count) give_up(a, order[first++]);
        return;
    }
    Round r = {.a = a, .file = file, .v = v};
    int tasks = 0;
    for (int k = first; k < count; ++k) {
        Item *p = a->v + order[k];
        int t = 0;
        while (t < tasks && a->v[r.task[t]].key.picture != p->key.picture) ++t;
        if (t < tasks) {
            Item *other = a->v + r.task[t];
            p->twin = other->twin;
            other->twin = order[k];
        } else r.task[tasks++] = order[k];
    }
    for (int k = 0; k < a->n; ++k)
        if (a->v[k].odd && a->v[k].print) r.task[tasks++] = k + ROUND;
    press_open(file, (Obj){0});
    file_share(file, true);
    parallel(file_pool(file), tasks, work_on, &r);
    file_share(file, false);
    for (int k = first; k < count; ++k)
        if (a->v[order[k]].print->made) account(s, a->v[order[k]].print);
}

static void release(Shelf *s, Item *p)
{
    if (p->print) let_go(s, p);
    mem_free(p->cover);
    p->cover = NULL;
}

void album_drop(Album *a)
{
    if (!a) return;
    while (a->now < a->n) release(a->shelf, a->v + a->now++);
    if (a->shelf) tidy(a->shelf);
    mem_free(a->v);
    mem_free(a);
}

// What has just been painted, off the page.
static bool lift(const Frame *im, const Item *p, Cutout *s)
{
    s->rgb = mem_new((size_t)s->w * (size_t)s->h, 3);
    for (int y = 0; s->rgb && y < s->h; ++y)
        memcpy(s->rgb + 3 * (size_t)y * (size_t)s->w,
               im->data + 3 * ((size_t)(p->y + y) * (size_t)im->w + (size_t)p->x), 3 * (size_t)s->w);
    return s->rgb != NULL;
}

// A picture that was here before and comes again will come again. One with a
// soft mask is made in this way in any case, unless it is enlarged.
static bool keep(Album *a, File *file, Frame *im, const Placed *op, Item *p, bool *painted)
{
    // It may have been here since the round began.
    if ((p->print = find(a->shelf, &p->key, p->hash))) {
        ++p->print->users;
        return p->print->made;
    }
    const Draw *d = op->draw;
    const DecodedMask *mask;
    const DecodedImage *img = image_kept(file, d->resource, &mask);
    const size_t bytes = (size_t)p->key.w * (size_t)p->key.h * (p->whole ? 3 : p->soft ? 4 : sizeof(Fine));
    uint64_t *seen = a->shelf->seen + p->hash % SEEN;
    const bool before = *seen == p->hash;
    *seen = p->hash;
    if (p->soft ? enlarged(file, d->resource, p) : !before) return false;
    if (bytes > KEPT / 2 || !(p->print = add(a->shelf, &p->key, p->hash))) return false;
    p->print->users = 1;
    if (p->whole && !p->odd && d->ink.alpha == 1 && d->ink.mode == NORMAL) {
        *painted = image_layer(file, im, op);
        p->print->made = *painted && lift(im, p, &p->print->cutout);
    } else if (picture_codec(file, d->resource) != BY_JPX)
        p->print->made = draw_cutout(file, op, p, img, mask, &p->print->cutout);
    if (p->print->made) account(a->shelf, p->print);
    return p->print->made;
}

int album_picture(Album **album, File *file, Frame *im, const Placed *v, int i, int n)
{
    Album *a = *album;
    if (!a) {
        Shelf *s = shelf(file);
        a = *album = s ? mem_zero(1, sizeof *a) : NULL;
        if (!a) return 0;
        a->shelf = s;
        a->end = i;
    }
    if (i >= a->end) {
        while (a->now < a->n) release(a->shelf, a->v + a->now++);
        tidy(a->shelf);
        gather(a, file, im, v, i, n);
    }
    while (a->now < a->n && a->v[a->now].at < i) release(a->shelf, a->v + a->now++);
    if (a->now == a->n || a->v[a->now].at != i) return 0;
    Item *p = a->v + a->now;
    bool painted = false;
    if (!p->print && !keep(a, file, im, v + i, p, &painted)) return painted;
    if (painted) return 1;
    if (!p->print->made) return 0;
    Pool *pool = file_pool(file);
    if (p->odd && !p->cover) {
        p->cover = mem_new((size_t)p->key.w * (size_t)p->key.h, 1);
        if (!p->cover || !image_cover(pool, v + i, p->x, p->y, p->key.w, p->key.h, p->cover)) return 0;
    }
    image_lay(pool, im, &p->print->cutout, p->x, p->y, p->cover, v[i].draw->ink.alpha, v[i].draw->ink.mode);
    return 1;
}
