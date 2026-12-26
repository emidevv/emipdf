// SPDX-License-Identifier: AGPL-3.0-or-later
#include "batch.h"
#include <stdio.h>
#include <string.h>

#define CHECK(x)                                                    \
    do {                                                            \
        if (!(x)) {                                                 \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); \
            return 1;                                               \
        }                                                           \
    } while (0)
static bool raster(const char *code, Byte *out)
{
    Scene scene = {.width = 16, .height = 16};
    Frame im = {.w = 16, .h = 16, .data = out};
    Batch batch = {.kind = POLYGONS, .code = {(const Byte *)code, strlen(code)}};
    Draw d = {.kind = BATCH, .ink = {.alpha = 1}, .batch = &batch};
    Placed v = {&d, IDENTITY, IDENTITY, {0, 0, 16, 16}};
    memset(out, 255, 16 * 16 * 3);
    bool ok = batch_stage(&scene, &batch, IDENTITY, (Pen){0}, NULL) && batch_paint(NULL, &im, &v);
    batch_drop(&scene);
    reset(&scene.arena);
    return ok;
}

static bool outlines(const char *code, const char *suffix)
{
    Scene scene = {.width = 16, .height = 16};
    Byte rgb[16 * 16 * 3] = {0};
    Frame im = {.w = 16, .h = 16, .data = rgb};
    Batch b = {.kind = OUTLINES, .code = {(const Byte *)suffix, strlen(suffix)}};
    Batch a = {.kind = OUTLINES, .code = {(const Byte *)code, strlen(code)}, .next = &b};
    Draw d = {.kind = BATCH, .ink = {.alpha = 1}, .batch = &a};
    Placed v = {&d, IDENTITY, IDENTITY, {0, 0, 16, 16}};
    Pen pen = {.width = .1, .join = 1};
    bool ok = batch_stage(&scene, &a, IDENTITY, pen, NULL) && batch_stage(&scene, &b, IDENTITY, pen, NULL) &&
              batch_paint(NULL, &im, &v);
    batch_drop(&scene);
    reset(&scene.arena);
    return ok;
}

// Independently classify subpixel positions in path space. The tiny
// rotated box stresses the affine strip integral. The long one cuts
// several cells and exercises the trapezoid and circular segment code.
static bool compare_stroke(double angle, int join, int large)
{
    Scene scene = {.width = 16, .height = 16};
    Byte rgb[16 * 16 * 3];
    memset(rgb, 255, sizeof rgb);
    Frame im = {.w = 16, .h = 16, .data = rgb};
    const char *s = large ? "-2 -1 4 2 re" : "-.33 -.27 .66 .54 re";
    Batch b = {.kind = OUTLINES, .code = {(const Byte *)s, strlen(s)}};
    Draw d = {.kind = BATCH, .ink = {.alpha = 1}, .batch = &b};
    Matrix m = {cos(angle), sin(angle), -sin(angle), cos(angle), 7.984, 8.018}, inv;
    if (join == 1) {
        m.a = -m.a;
        m.b = -m.b;
    }
    Placed v = {&d, m, IDENTITY, {0, 0, 16, 16}};
    Pen pen = {.width = .191, .join = join, .miter = 10};
    bool ok = invert(m, &inv) && batch_stage(&scene, &b, m, pen, NULL) && batch_paint(NULL, &im, &v);
    batch_drop(&scene);
    reset(&scene.arena);
    if (!ok) return false;
    enum { N = 384 };
    for (int y = 5; y <= 10; ++y)
        for (int x = 5; x <= 10; ++x) {
            int n = 0;
            if (large || (x >= 7 && x <= 8 && y >= 7 && y <= 8)) {
                double r = .5 * pen.width;
                for (int j = 0; j < N; ++j)
                    for (int i = 0; i < N; ++i) {
                        Point p = map(inv, x + (i + .5) / N, y + (j + .5) / N);
                        double dx = fabs(p.x) - (large ? 2 : .33), dy = fabs(p.y) - (large ? 1 : .27);
                        if ((dx < -r && dy < -r) || dx > r || dy > r) continue;
                        n += (dx < 0 || dy < 0 || !join || (join == 1 ? dx * dx + dy * dy <= r * r : dx + dy <= r));
                    }
            }
            if (abs(rgb[(y * 16 + x) * 3] - channel(1 - (double)n / (N * N))) > 1) return false;
        }
    return true;
}

// A line that crosses itself all over is the same picture in any memory.
static bool same_line(void)
{
    enum { SIDE = 64, CORNERS = 2000, COPIES = 6 };
    static Vertex v[CORNERS];
    static Byte rgb[2][SIDE * SIDE * 3];
    for (int i = 0; i < CORNERS; ++i)
        v[i] = (Vertex){{32 + 30 * sin(.13 * i), 32 + 30 * sin(.171 * i)}, i ? LINE : MOVE};
    Dust *all[COPIES];
    bool ok = true;
    for (int i = 0; i < COPIES; ++i) ok = (all[i] = dust_new(SIDE, SIDE)) && ok;
    for (int i = 0; i < COPIES && ok; ++i) {
        Byte *out = rgb[i > 0];
        memset(out, 255, sizeof *rgb);
        ok = dust_stroke(all[i], (Path){v, CORNERS}, IDENTITY, (Box){0, 0, SIDE, SIDE}, &(Pen){.width = .6},
                         (Color){0}) > 0 &&
             dust_settle(all[i], NULL, &(Frame){.w = SIDE, .h = SIDE, .data = out}) &&
             !memcmp(rgb[0], out, sizeof *rgb);
    }
    for (int i = 0; i < COPIES; ++i) dust_drop(all[i]);
    return ok;
}

int main(void)
{
    CHECK(same_line());
    for (int j = 0; j < 3; ++j)
        for (int k = 0; k < 2; ++k)
            for (int i = 0; i < 5; ++i) CHECK(compare_stroke(i * .197, j, k));
    CHECK(outlines("1 1 4 4 re 6 1 4 4 re", "12 1 2 4 re 6 6 4 4 re 1 6 4 4 re"));
    CHECK(!outlines("1 1 4 4 re 1 1 4 4 re", "6 1 4 4 re"));
    CHECK(!outlines("1 1 4 4 re 6 1 4 4 re", "1 1 4 4 re"));
    CHECK(!outlines("1 1 4 4 re", "5.05 1 4 4 re"));
    CHECK(!outlines("1 1 4 4 re", "1 1 m 5 1 l 2 4 l h"));
    Byte rgb[16 * 16 * 3];
    CHECK(raster("0 0 0 rg .25 .5 5.5 4 re f", rgb));
    for (int y = 0; y < 16; ++y)
        for (int x = 0; x < 16; ++x) {
            double dy = y > 4 ? 0 : (y == 0 || y == 4) ? .5 : 1;
            double dx = x > 5 ? 0 : (x == 0 || x == 5) ? .75 : 1;
            CHECK(rgb[(16 * y + x) * 3] == channel(1 - dx * dy));
        }
    CHECK(raster("0 0 0 rg 0 0 m 7 0 l 0 7 l h f", rgb));
    for (int y = 0; y < 16; ++y)
        for (int x = 0; x < 16; ++x) {
            int want = x + y < 6 ? 0 : x + y == 6 ? 128 : 255;
            CHECK(abs(rgb[(16 * y + x) * 3] - want) <= 1);
        }
    CHECK(raster("1 0 0 rg 0 0 4 4 re f 0 1 0 rg 1 1 4 4 re f", rgb));
    CHECK(rgb[0] == 255 && rgb[1] == 0 && rgb[51] == 0 && rgb[52] == 255);
    CHECK(raster("0 0 0 rg 0 0 m 2 2 l 2 0 l 0 2 l h f", rgb));
    CHECK(rgb[0] == 128 && rgb[3] == 128 && rgb[48] == 128 && rgb[51] == 128);
    CHECK(raster("0 0 0 rg 0 0 m 1 0 l 1 1 l 0 1 l 0 0 l 0 1 l 1 1 l 1 0 l h f", rgb));
    CHECK(rgb[0] == 255);
    CHECK(raster("0 0 0 rg 0 0 m 1 0 l 1 1 l 0 1 l 0 0 l 1 0 l 1 1 l 0 1 l h f", rgb));
    CHECK(rgb[0] == 0);
    CHECK(!raster("0 0 0 rg 0 0 m 2 2 3 2 4 2 c 1 1 l h f", rgb));
    CHECK(!raster("0 0 0 rg 0 0 1 1 re f % f", rgb));
    CHECK(!raster("0 0 0 rg 0 0 1 1 re faked", rgb));
    CHECK(raster("0 0 0 rg 0 0 1 1 re f % f\n", rgb));
    CHECK(!mem_used());
    puts("Polygon integration and split checks passed");
    return 0;
}
