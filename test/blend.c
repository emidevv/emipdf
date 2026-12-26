// SPDX-License-Identifier: AGPL-3.0-or-later
#include "blend.h"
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
    BlendPixel black = {0, 0, 0, 1}, white = {1, 1, 1, 1};
    CHECK(blend_over(black, white, DODGE).r == 1);
    CHECK(blend_over(white, black, BURN).g == 0);
    BlendPixel mid = {.25f, .5f, .75f, 1};
    CHECK(blend_over(mid, white, DODGE).g == 1);
    CHECK(blend_over(mid, black, BURN).b == 0);
    Byte rgb[9];
    Frame im = {.w = 3, .h = 1, .data = rgb};
    Builder box = {0};
    CHECK(rectangle(&box, 0, 0, 1, 1));
    Draw last = {
        .kind = FILL, .ctm = {2, 0, 0, 1, 1.5, 0}, .path = view_path(&box), .ink = {.color = {0, 0, 1}, .alpha = 0}};
    Draw first = {.kind = FILL,
                  .ctm = {3, 0, 0, 1, 0, 0},
                  .path = view_path(&box),
                  .ink = {.color = {1, 0, 0}, .alpha = 1},
                  .next = &last};
    Program group = {.first = &first,
                     .last = &last,
                     .matrix = IDENTITY,
                     .box = {0, 0, 3, 1},
                     .isolated = true,
                     .knockout = true,
                     .group = true,
                     .complete = true};
    Draw call = {.kind = FORM, .ctm = IDENTITY, .ink = {.alpha = 1}, .child = &group};
    Placed op = {&call, IDENTITY, IDENTITY, {0, 0, 3, 1}};
    memset(rgb, 255, sizeof rgb);
    CHECK(blend_form(NULL, &im, &op));
    const Byte empty[] = {255, 0, 0, 255, 128, 128, 255, 255, 255};
    CHECK(!memcmp(rgb, empty, sizeof rgb));
    last.ink.alpha = .5;
    group.box.x0 = .25;
    memset(rgb, 255, sizeof rgb);
    CHECK(blend_form(NULL, &im, &op));
    const Byte half[] = {255, 64, 64, 191, 64, 128, 128, 128, 255};
    CHECK(!memcmp(rgb, half, sizeof rgb));
    group.box.x0 = 0;
    group.isolated = false;
    last.ink.mode = MULTIPLY;
    memset(rgb, 128, sizeof rgb);
    rgb[3] = 126;
    CHECK(blend_form(NULL, &im, &op));
    const Byte tint[] = {255, 0, 0, 159, 32, 64, 64, 64, 128};
    CHECK(!memcmp(rgb, tint, sizeof rgb));
    last.ink.pattern = &group;
    CHECK(!blend_form(NULL, &im, &op) && !memcmp(rgb, tint, sizeof rgb));
    clear_path(&box);
    CHECK(!mem_used());
    puts("Knockout group checks passed");
    return 0;
}
