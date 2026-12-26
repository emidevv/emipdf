// SPDX-License-Identifier: AGPL-3.0-or-later
#include "rect.h"
#include <stdio.h>
#include <string.h>
#define CHECK(x)                                                    \
    do {                                                            \
        if (!(x)) {                                                 \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); \
            return 1;                                               \
        }                                                           \
    } while (0)

int main(void)
{
    Byte rgb[12], white[12];
    memset(white, 255, sizeof white);
    Frame im = {.w = 2, .h = 2, .data = rgb};
    Builder box = {0};
    CHECK(rectangle(&box, 0, 0, 1, 1));
    Draw d[3] = {0};
    Placed v[3];
    for (int i = 0; i < 3; ++i) {
        d[i].ink.alpha = 1;
        d[i].path = view_path(&box);
        v[i] = (Placed){&d[i], {1.5, 0, 0, .75, .5, .5 * i}, IDENTITY, {0, 0, 2, 2}};
    }
    d[0].ink.color.r = 1;
    d[1].ink.color.g = 1;
    d[2].ink.color.b = 1;
    const Byte want[] = {191, 191, 128, 128, 128, 0, 159, 159, 255, 64, 64, 255};
    CHECK(rect_stack(NULL, &im, v, 3, true, NULL));
    CHECK(!memcmp(rgb, want, 12));
    for (int i = 0; i < 3; ++i) v[i].ctm = (Matrix){0, 1.5, .75, 0, .5 * i, .5};
    CHECK(rect_stack(NULL, &im, v, 3, false, white));
    for (int i = 0; i < 4; ++i) CHECK(!memcmp(rgb + 3 * i, want + 3 * (i / 2 + i % 2 * 2), 3));
    for (int i = 0; i < 3; ++i) v[i].ctm = (Matrix){1.5, 0, 0, -.75, .5, 2 - .5 * i};
    CHECK(rect_stack(NULL, &im, v, 3, true, NULL));
    CHECK(!memcmp(rgb, want + 6, 6) && !memcmp(rgb + 6, want, 6));
    Byte saved[12];
    memcpy(saved, rgb, 12);
    v[2].ctm.f = 1.8;
    CHECK(!rect_stack(NULL, &im, v, 3, true, NULL) && !memcmp(saved, rgb, 12));
    v[2].ctm.f = 1;
    d[1].ink.alpha = .5;
    CHECK(!rect_stack(NULL, &im, v, 3, true, NULL) && !memcmp(saved, rgb, 12));
    Placed strips[101];
    d[0].ink.color = (Color){.3, .3, .3};
    for (int i = 0; i < 101; ++i) {
        strips[i] = v[0];
        strips[i].ctm = (Matrix){2, 0, 0, .03, 0, i * (2. / 101)};
    }
    CHECK(rect_stack(NULL, &im, strips, 101, true, NULL));
    for (int i = 0; i < 12; ++i) CHECK(rgb[i] == 77);
    clear_path(&box);
    CHECK(!mem_used());
    puts("Rectangle integration checks passed");
    return 0;
}
