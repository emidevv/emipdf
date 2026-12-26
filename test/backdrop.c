// SPDX-License-Identifier: AGPL-3.0-or-later
#include "backdrop.h"
#include <stdio.h>
#include <string.h>

#define CHECK(x)                                                    \
    do {                                                            \
        if (!(x)) {                                                 \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); \
            return 1;                                               \
        }                                                           \
    } while (0)

static bool compare(Backdrop **slot, Pool *pool, Frame *im, List list)
{
    size_t size = (size_t)im->w * im->h * 3;
    Byte copy[32 * 48 * 3];
    Frame out = *im;
    out.data = copy;
    const Byte *pixels = backdrop(slot, pool, im, list);
    return pixels && paint(pool, im, list.v, list.n, true) &&
           paint_over(pool, &out, list.v + list.prefix, list.n - list.prefix, true, pixels) &&
           !memcmp(copy, im->data, size);
}

int main(void)
{
    Pool *pool = pool_create();
    Backdrop *entry = NULL;
    Byte pixels[32 * 48 * 3];
    Frame im = {.data = pixels, .w = 32, .h = 48};
    Vertex box[] = {{{0, 0}, MOVE}, {{10, 0}, LINE}, {{10, 10}, LINE}, {{0, 10}, LINE}};
    Vertex reverse[] = {{{10, 0}, MOVE}, {{0, 0}, LINE}, {{0, 10}, LINE}, {{10, 10}, LINE}, {{10, 0}, CLOSE}};
    Draw ops[66] = {0};
    Placed v[66];
    List list = {.v = v, .n = 66, .prefix = 65};
    for (int i = 0; i < list.n; ++i) {
        ops[i].ink.alpha = 1;
        ops[i].path = (Path){box, 4};
        ops[i].ink.color = (Color){i % 2, (i / 2) % 2, .33};
        Matrix m = IDENTITY;
        m.e = (i % 4) * 7 + .25;
        m.f = (i / 4 % 8) * 5 + .375;
        v[i] = (Placed){&ops[i], m, IDENTITY, {0, 0, im.w, im.h}};
    }
    CHECK(compare(&entry, pool, &im, list));
    const Byte *old = backdrop(&entry, pool, &im, list);
    ops[0].path = (Path){reverse, 5};
    CHECK(old == backdrop(&entry, pool, &im, list));
    ops[64].ink.color.r = .72;
    CHECK(compare(&entry, pool, &im, list));
    v[64].ctm.f = 23.625;
    CHECK(compare(&entry, pool, &im, list));
    v[64].ctm.c = .75;
    CHECK(compare(&entry, pool, &im, list));
    v[64].bounds.y1 = 27.125;
    CHECK(compare(&entry, pool, &im, list));
    box[1].p.y = 4;
    CHECK(compare(&entry, pool, &im, list));
    ops[23].ink.alpha = .75;
    CHECK(!backdrop(&entry, pool, &im, list));
    ops[23].ink.alpha = 1;
    ops[21].kind = STROKE;
    CHECK(!backdrop(&entry, pool, &im, list));
    box[1].p.y = 0;
    v[0].ctm = IDENTITY;
    v[1].ctm = IDENTITY;
    v[1].ctm.e = 11;
    v[1].ctm.f = 1;  // both axes change, so the stack optimization declines
    Placed *long_list = mem_new(32769, sizeof(Placed));
    CHECK(long_list);
    for (int i = 0; i < 32768; ++i) long_list[i] = v[0];
    long_list[32768] = v[1];
    CHECK(paint(pool, &im, long_list, 32769, true));
    Byte saved[sizeof pixels];
    memcpy(saved, pixels, sizeof pixels);
    CHECK(paint(pool, &im, v, 2, true) && !memcmp(saved, pixels, sizeof pixels));
    CHECK(paint(pool, &im, NULL, 0, false) && !memcmp(saved, pixels, sizeof pixels));
    mem_free(long_list);
    backdrop_drop(entry);
    pool_drop(pool);
    CHECK(!mem_used());
    puts("Backdrop checks passed");
    return 0;
}
