// SPDX-License-Identifier: AGPL-3.0-or-later
#include "points.h"
#include <stdio.h>
#include <string.h>

#define CHECK(x)                                                    \
    do {                                                            \
        if (!(x)) {                                                 \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); \
            return 1;                                               \
        }                                                           \
    } while (0)
typedef struct {
    double x, y, r;
    Color color;
} Circle;

// Two coordinates can advance together for many strokes and then
// separate. A single long stroke still has to reach the size check.
static int rows(void)
{
    Arena arena = {0};
    Pen pen = {.width = 1, .cap = 1};
    for (int step = -1; step <= 1; step += 2)
        for (int stray = 0; stray < 3; ++stray) {
            Buffer code = {0};
            for (int i = 0; i < 80; ++i) {
                char line[80];
                int x = 400 + i * step;
                int a = i == 47 && stray == 1 ? 900 : x;
                int b = i == 47 && stray == 2 ? 900 : x;
                int n = snprintf(line, sizeof line, "%d 5 m %d 5 l S\n", a, b);
                CHECK(n > 0 && (size_t)n < sizeof line && append(&code, line, (size_t)n, 65536));
            }
            bool stroke = false;
            Lexer s = lexer(bytes(&code));
            PointRun *r = points_scan(&arena, &s, &stroke, IDENTITY, pen, false, NULL);
            CHECK(r && stroke && s.p == s.end - 1 && points_fit(r, IDENTITY, pen) == !stray);
            discard(&code);
            reset(&arena);
        }
    return 0;
}

int main(void)
{
    CHECK(!rows());
    Arena arena = {0};
    Buffer code = {0};
    double width = 1;
    Color ink = {0};
    int channels = 0;
    Circle circles[27];
    for (int i = 0; i < 27; ++i) {
        char line[160];
        double w = (i % 7 + 1) * .625;
        int x = i % 6 * 3 - 1, y = i / 6 * 2;
        const char *color = i % 3 == 0 ? ".25 G" : i % 3 == 1 ? "1 0 0 RG" : "0 .5 1 RG";
        circles[i] = (Circle){x, y, w * .5,
                              i % 3 == 0   ? (Color){.25, .25, .25}
                              : i % 3 == 1 ? (Color){1, 0, 0}
                                           : (Color){0, .5, 1}};
        int n = snprintf(line, sizeof line, "%g w %s %d %d m %d %d l S\n", w, color, x, y, x, y);
        CHECK(n > 0 && (size_t)n < sizeof line && append(&code, line, (size_t)n, 65536));
        if (i == 9) {
            Lexer q = lexer(bytes(&code));
            CHECK(!points_dots(&arena, &q, &width, &ink, &channels));
            CHECK(q.p == code.data && width == 1 && !channels);
        }
    }
    const char suffix[] = " .2 G 2 2 m 2 3 l S";
    size_t before = code.len;
    CHECK(append(&code, suffix, sizeof suffix - 1, 65536));
    Lexer q = lexer(bytes(&code));
    PointRun *run = points_dots(&arena, &q, &width, &ink, &channels);
    CHECK(run && q.p == code.data + before - 1 && width == 2 * circles[26].r);
    CHECK(ink.b == 1 && ink.g == .5 && channels == 3);
    Draw d = {.kind = POINTS, .ink = {.alpha = 1}, .pen = {.width = width, .cap = 1}, .points = run};
    Placed v = {&d, IDENTITY, IDENTITY, {1, 0, 15, 10}};
    Byte samples[16 * 12 * 3];
    Frame im = {.w = 16, .h = 12, .data = samples};
    memset(samples, 255, sizeof samples);
    CHECK(points_layer(NULL, &im, &v, 1));
    for (int y = 0; y < 12; ++y)
        for (int x = 0; x < 16; ++x) {
            Color sum = {0};
            enum { N = 192 };
            for (int j = 0; j < N; ++j)
                for (int i = 0; i < N; ++i) {
                    Color c = {1, 1, 1};
                    for (int k = 0; k < 27; ++k) {
                        Circle dot = circles[k];
                        double dx = x + (i + .5) / N - dot.x, dy = y + (j + .5) / N - dot.y;
                        if (x >= 1 && x < 15 && y < 10 && dx * dx + dy * dy <= dot.r * dot.r) c = dot.color;
                    }
                    sum.r += c.r;
                    sum.g += c.g;
                    sum.b += c.b;
                }
            Byte *rgb = samples + (y * 16 + x) * 3;
            CHECK(abs(rgb[0] - channel(sum.r / (N * N))) <= 1 && abs(rgb[1] - channel(sum.g / (N * N))) <= 1 &&
                  abs(rgb[2] - channel(sum.b / (N * N))) <= 1);
        }
    // As paths they are the same dots, one path for each of these.
    CHECK(points_count(run, 7000) == 27 * 256 && !points_count(run, 6900));
    for (int i = 0; i < 27; ++i) {
        Path path;
        Pen pen = {.cap = 1};
        Color c;
        CHECK(run && points_next(&arena, &run, &path, &pen, &c, 0) && path.n == 2);
        CHECK(path.v[0].verb == MOVE && path.v[1].verb == LINE && path.v[0].p.x == circles[i].x &&
              path.v[1].p.y == circles[i].y);
        CHECK(pen.width == 2 * circles[i].r && c.r == circles[i].color.r && c.g == circles[i].color.g &&
              c.b == circles[i].color.b);
    }
    CHECK(!run);
    // Boxes in even and in uneven steps, some of them drawn the other way round.
    code.len = 0;
    enum { EVEN = 2500, ALL = 2600 };
    for (int i = 0; i < ALL; ++i) {
        char line[80];
        int n = snprintf(line, sizeof line, "%d %d %d 1 re f\n", i < EVEN ? 1000 + 3 * i : 1000 + i * i % 97,
                         i < EVEN ? 10 : i, i % 3 && i >= EVEN ? -2 : 2);
        CHECK(n > 0 && append(&code, line, (size_t)n, 1 << 20));
    }
    q = lexer(bytes(&code));
    bool stroke = true;
    int seen = 0;
    run = points_scan(&arena, &q, &stroke, IDENTITY, (Pen){0}, false, NULL);
    CHECK(run && !points_joined(run, 1));
    while (run) {
        Path path;
        CHECK(points_next(&arena, &run, &path, NULL, NULL, 0) && path.n % 5 == 0);
        for (int i = 0; i < path.n; i += 5, ++seen) {
            const Vertex *p = path.v + i;
            double x = seen < EVEN ? 1000 + 3 * seen : 1000 + seen * seen % 97, back = seen % 3 && seen >= EVEN ? 2 : 0;
            CHECK(p[0].verb == MOVE && p[4].verb == CLOSE && p[0].p.x == x - back && p[1].p.x == x - back + 2);
            CHECK(p[0].p.y == (seen < EVEN ? 10 : seen) && p[2].p.y == p[0].p.y + 1);
        }
    }
    CHECK(seen == ALL && !stroke);
    // Marks that are drawn twice, and three times.
    code.len = 0;
    for (int i = 0; i < 60; ++i) {
        char line[80];
        int n = snprintf(line, sizeof line, "%d 5 m %d 9 l S\n", i < 40 ? i / 2 * 7 : i / 3 * 7,
                         i < 40 ? i / 2 * 7 : i / 3 * 7);
        CHECK(n > 0 && append(&code, line, (size_t)n, 1 << 20));
    }
    q = lexer(bytes(&code));
    seen = 0;
    for (run = points_scan(&arena, &q, &stroke, IDENTITY, (Pen){.width = 1}, false, NULL); run;) {
        Path path;
        CHECK(stroke && points_next(&arena, &run, &path, NULL, NULL, 0) && path.n >= 2 && path.n <= 4);
        CHECK(path.n == 2 || path.v[0].p.x != path.v[2].p.x);
        seen += path.n / 2;
    }
    CHECK(seen == 60);
    // Runs of dark dots in a raster, column by column. A few of them are one path.
    for (int many = 100; many <= 1200; many += 1100) {
        code.len = 0;
        for (int i = 0; i < many; ++i) {
            char line[80];
            int n = snprintf(line, sizeof line, "%.2f %.2f %.2f %d re f\n", i / 5 * 1.3, i % 5 * 7.9, 1.3, 1 + i * i % 4);
            CHECK(n > 0 && append(&code, line, (size_t)n, 1 << 20));
        }
        q = lexer(bytes(&code));
        run = points_scan(&arena, &q, &stroke, IDENTITY, (Pen){0}, false, NULL);
        CHECK(run && points_count(run, many) == many);
        CHECK(points_joined(run, 1) == (many > 1000));
    }
    // Two boxes side by side, again and again, are none.
    code.len = 0;
    for (int i = 0; i < 100; ++i) {
        const char *box = i % 2 ? "3 3 2 .3 re f\n" : "5 3 2 .3 re f\n";
        CHECK(append(&code, box, strlen(box), 1 << 20));
    }
    q = lexer(bytes(&code));
    run = points_scan(&arena, &q, &stroke, IDENTITY, (Pen){0}, false, NULL);
    CHECK(run && !points_joined(run, 1));
    reset(&arena);
    discard(&code);
    CHECK(!mem_used());
    puts("Varying-width dot checks passed");
    return 0;
}
