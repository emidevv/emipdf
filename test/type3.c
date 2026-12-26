// SPDX-License-Identifier: AGPL-3.0-or-later
#include "type3.h"
#include <stdio.h>
#include <string.h>

#define CHECK(x)                                                    \
    do {                                                            \
        if (!(x)) {                                                 \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); \
            return 1;                                               \
        }                                                           \
    } while (0)
#define BYTES(s) \
    (Bytes) { (const Byte *)s, strlen(s) }

int main(void)
{
    Arena a = {0};
    Glyph g = {0};
    Matrix m = {.a = .002, .d = .001, .e = .25, .f = -.125};
    CHECK(type3_outline(BYTES("500 0 0 0 600 700 d1 0 0 500 500 re f"), m, 500, &a, &g));
    Box b;
    CHECK(g.advance == 1 && path_box(g.path, &b) && b.x0 == .25 && b.y0 == -.125 && b.x1 == 1.25 && b.y1 == .375);
    CHECK(type3_outline(BYTES("500 0 0 0 600 700 d1 0 0 m 50 0 l 70 200 300 500 500 0 c h f"), m, 500, &a, &g));
    CHECK(g.path.n == 6 && g.path.v[2].verb == CONTROL);
    CHECK(!type3_outline(BYTES("500 0 d0 1 g 0 0 500 500 re f"), m, 500, &a, &g));
    CHECK(!type3_outline(BYTES("500 0 0 0 600 700 d1 0 0 700 500 re f"), m, 500, &a, &g));
    CHECK(!type3_outline(BYTES("500 0 0 0 600 700 d1 0 0 500 500 re f 0 g"), m, 500, &a, &g));
    CHECK(!type3_outline(BYTES("500 0 0 0 600 700 d1 0 0 500 500 re f"), m, 501, &a, &g));
    CHECK(g.path.n == 6);
    CHECK(type3_outline(BYTES("500 0 0 0 0 0 d1"), m, 500, &a, &g) && !g.path.n && g.advance == 1);
    reset(&a);
    CHECK(!mem_used());
    puts("Type 3 stencil outline checks passed");
    return 0;
}
