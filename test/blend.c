// SPDX-License-Identifier: AGPL-3.0-or-later
#include "blend.h"
#include <stdio.h>
#include <stdlib.h>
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

    // A turn maps a retraced stroke onto the same vertical line. Only the
    // middle twenty pixels of the centreline lie in the form.
    Vertex line[] = {{{-18, -24}, MOVE}, {{18, 24}, LINE}, {{-18, -24}, LINE}};
    Draw pen = {.kind = STROKE,
                .ctm = IDENTITY,
                .path = {line, 3},
                .ink = {.alpha = 1},
                .pen = {.width = .25, .join = 1}};
    Program form = {.first = &pen, .last = &pen, .matrix = IDENTITY, .box = {-8, -8, 8, 8}, .complete = true};
    Draw turned = {.kind = FORM, .child = &form, .ink = {.alpha = 1}, .stroke_alpha = 1};
    Placed copy = {&turned, {.8, .6, -.6, .8, 20.5, 20}, IDENTITY, {0, 0, 40, 40}};
    Byte paper[40 * 40 * 3];
    Frame square = {.w = 40, .h = 40, .data = paper};
    memset(paper, 255, sizeof paper);
    CHECK(blend_form(NULL, &square, &copy));
    int sum = 0;
    for (int y = 0; y < 40; ++y) sum += 255 - paper[3 * (40 * y + 20)];
    CHECK(paper[3 * (40 * 20 + 20)] == 191);
    CHECK(abs(sum - 5 * 255) <= 10);
    CHECK(!mem_used());
    puts("Knockout group checks passed");
    return 0;
}
