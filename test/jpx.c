// SPDX-License-Identifier: AGPL-3.0-or-later
// JPEG 2000 files: our decoder beside that of the library, at every level.
//
//     test-jpx [-v] FILE...               the same samples, for 9/7 wavelets within one level
//     test-jpx --time ROUNDS LEVEL FILE...    milliseconds of both; --ours: only of ours
//     test-jpx --damage ROUNDS SEED FILE...   flipped, cut and moved bytes: no crash, no hang
#include "../src/fallback.c"
#include "openjpeg.h"
#include <stdio.h>
#include <time.h>

static double now(int clock)
{
    struct timespec t;
    clock_gettime(clock, &t);
    return (double)t.tv_sec * 1000 + (double)t.tv_nsec / 1e6;
}

static Buffer read_file(const char *path)
{
    Buffer b = {0};
    FILE *f = fopen(path, "rb");
    Byte part[65536];
    for (size_t n; f && (n = fread(part, 1, sizeof part, f));)
        if (!append(&b, part, n, 512u << 20)) break;
    if (f) fclose(f);
    return b;
}

static void from_ycc(Byte *c, size_t size)
{
    for (const Byte *end = c + size; c < end; c += 3) {
        double y = c[0] / 255., b = (c[1] - 128) / 255., r = (c[2] - 128) / 255.;
        c[0] = channel(y + 1.402 * r);
        c[1] = channel(y - .344136 * b - .714136 * r);
        c[2] = channel(y + 1.772 * b);
    }
}

// The same as wavelet_samples() with the decoder of the library
static bool library_samples(Plane *p, Bytes raw, int level, bool indexed, int parts)
{
    if (raw.len < 12 || raw.len > (256u << 20)) return false;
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
            img = read_level(&input, --used, indexed);
        }
        int n = 0, all = img ? (int)img->numcomps : 0;
        ok = img && img->comps && all;
        for (int i = 0; ok && i < all; ++i) {
            struct opj_image_comp *c = img->comps + i;
            ok = c->data && c->dx && c->dy && c->w && c->h && c->prec && c->prec <= 16 && !c->x0 && !c->y0;
            if (!c->alpha) ok = ok && n++ == i;
        }
        if (parts && n == parts + 1) n = parts;
        ok = ok && (!parts || n == parts) && !img->x0 && !img->y0;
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
        ok = ok && img->color_space != OPJ_CLRSPC_EYCC;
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

// What is different, and where first.
typedef struct {
    size_t count, wrong, first;
    int most;
} Difference;
static Difference compare(const Plane *a, const Plane *b)
{
    Difference d = {.count = a->hold.len};
    for (size_t i = 0; i < d.count; ++i) {
        int e = abs(a->hold.data[i] - b->hold.data[i]);
        if (e && !d.wrong++) d.first = i;
        if (e > d.most) d.most = e;
    }
    return d;
}

static bool same_shape(const Plane *a, const Plane *b)
{
    return a->w == b->w && a->h == b->h && a->n == b->n && a->wide == b->wide && a->high == b->high &&
           a->shift == b->shift;
}

static bool check(Pool *pool, const char *path, bool loud)
{
    Buffer file = read_file(path);
    bool good = true;
    for (int indexed = 0; indexed < 2; ++indexed)
        for (int level = 0; level < 6; ++level) {
            JpxPicture q;
            Jpx *j = jpx_open(pool, bytes(&file), level, indexed, &q);
            bool read = j != NULL;
            int parts = read ? q.inks : 0;
            jpx_close(j);
            Plane a = {0}, b = {0};
            bool mine = read && wavelet_samples(&a, pool, bytes(&file), level, indexed, parts);
            bool theirs = library_samples(&b, bytes(&file), level, indexed, parts);
            const char *say = NULL;
            Difference d = {0};
            if (!read) say = theirs ? "NOT READ" : "neither";
            else if (mine != theirs) say = mine ? "only ours" : "REFUSED";
            else if (mine) {
                if (!same_shape(&a, &b)) say = "SHAPE";
                else {
                    d = compare(&a, &b);
                    if (d.most > 1) say = "DIFFERENT";
                    else if (d.most) say = "one level";
                }
            }
            if (say && (loud || *say < 'a')) {
                printf("%s level %d%s: %s", path, level, indexed ? " raw" : "", say);
                if (d.wrong)
                    printf(" %zu of %zu samples, up to %d, first at %zu,%zu of %dx%dx%d", d.wrong, d.count, d.most,
                           d.first / (size_t)a.n % (size_t)a.w, d.first / a.stride, a.w, a.h, a.n);
                else if (mine && theirs)
                    printf(" %dx%dx%d %g,%g, theirs %dx%dx%d %g,%g", a.w, a.h, a.n, a.wide, a.high, b.w, b.h, b.n,
                           b.wide, b.high);
                printf("\n");
            }
            if (say && *say < 'a') good = false;
            drop_plane(&a);
            drop_plane(&b);
        }
    discard(&file);
    return good;
}

static void measure(Pool *pool, const char *path, int rounds, int level, bool both)
{
    Buffer file = read_file(path);
    for (int own = !both; own < 2; ++own) {
        double best = 1e9, cpu = 1e9;
        for (int i = 0; i < rounds; ++i) {
            Plane p = {0};
            double t = now(CLOCK_MONOTONIC), c = now(CLOCK_PROCESS_CPUTIME_ID);
            for (int parts = 0; parts < 6; ++parts)
                if (own ? wavelet_samples(&p, pool, bytes(&file), level, false, parts)
                        : library_samples(&p, bytes(&file), level, false, parts))
                    break;
            t = now(CLOCK_MONOTONIC) - t;
            c = now(CLOCK_PROCESS_CPUTIME_ID) - c;
            if (t < best) best = t;
            if (c < cpu) cpu = c;
            drop_plane(&p);
        }
        printf("%s%8.2f ms %8.2f cpu", own ? "   ours" : "library", best, cpu);
    }
    printf("   %s\n", path);
    discard(&file);
}

static uint32_t state = 1;
static uint32_t any(void)
{
    state += 0x9e3779b9u;
    uint32_t z = state;
    z = (z ^ (z >> 16)) * 0x85ebca6bu;
    z = (z ^ (z >> 13)) * 0xc2b2ae35u;
    return z ^ (z >> 16);
}

// Mostly in the headers, which are at the start.
static size_t somewhere(size_t n) { return any() % 3 ? any() % (n < 400 ? n : 400) : any() % n; }

static void damage(Pool *pool, const char *path, int rounds)
{
    Buffer file = read_file(path);
    double worst = 0;
    int read = 0;
    for (int i = 0; file.len > 16 && i < rounds; ++i) {
        size_t n = file.len;
        Byte *p = mem_new(n, 1);
        memcpy(p, file.data, n);
        for (int k = 1 + (int)(any() % 4); k--;) {
            size_t at = somewhere(n);
            switch (any() % 5) {
            case 0: p[at] ^= (Byte)(1 << any() % 8); break;
            case 1: p[at] = (Byte)any(); break;
            case 2: p[at] = any() & 1 ? 255 : 0; break;
            case 3:
                if (at > 12 && any() % 4 == 0) n = at;
                break;
            default: {
                size_t from = somewhere(n), m = 1 + any() % 16;
                if (from + m <= n && at + m <= n) memmove(p + at, p + from, m);
            }
            }
        }
        // Without room behind the last byte, for the sanitizer
        Byte *exact = mem_new(n, 1);
        memcpy(exact, p, n);
        JpxPicture q;
        double t = now(CLOCK_MONOTONIC);
        Jpx *j = jpx_open(pool, (Bytes){exact, n}, (int)(any() % 6), any() & 1, &q);
        Buffer samples = {0};
        read += j && jpx_samples(j, q.n, &samples);
        discard(&samples);
        jpx_close(j);
        t = now(CLOCK_MONOTONIC) - t;
        if (t > worst) worst = t;
        mem_free(exact);
        mem_free(p);
    }
    printf("%s: %d of %d damaged files read, at most %.0f ms\n", path, read, rounds, worst);
    discard(&file);
}

int main(int argc, char **argv)
{
    Pool *pool = pool_create();
    bool good = true, loud = false;
    if (argc > 4 && (!strcmp(argv[1], "--time") || !strcmp(argv[1], "--ours")))
        for (int i = 4; i < argc; ++i) measure(pool, argv[i], atoi(argv[2]), atoi(argv[3]), argv[1][2] == 't');
    else if (argc > 4 && !strcmp(argv[1], "--damage")) {
        state = (uint32_t)atoi(argv[3]);
        for (int i = 4; i < argc; ++i) damage(pool, argv[i], atoi(argv[2]));
    } else
        for (int i = 1; i < argc; ++i) {
            if (!strcmp(argv[i], "-v")) {
                loud = true;
                continue;
            }
            good &= check(pool, argv[i], loud);
            fflush(stdout);
        }
    pool_drop(pool);
    return !good;
}
