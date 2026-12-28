// SPDX-License-Identifier: AGPL-3.0-or-later
#include "paint.h"
#include "dash.h"
#include <stdio.h>
#define CHECK(x)                                                    \
    do {                                                            \
        if (!(x)) {                                                 \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); \
            return 1;                                               \
        }                                                           \
    } while (0)

static int starts(const Builder *out)
{
    int n = 0;
    for (int i = 0; i < out->n; ++i) n += out->v[i].verb == MOVE;
    return n;
}

static bool has(const Builder *out, double x, double y)
{
    for (int i = 0; i < out->n; ++i)
        if (out->v[i].p.x == x && out->v[i].p.y == y) return true;
    return false;
}

// Is there a dot of radius 1 around (x,0)? It has the area of the circle.
static bool dot(const Builder *out, double x)
{
    for (int i = 0, k; i < out->n; i = k) {
        double area = 0, side = 0;
        for (k = i + 1; k < out->n && out->v[k].verb != MOVE; ++k) {
            Point a = out->v[k - 1].p, b = out->v[k].p;
            double part = .5 * (a.x * b.y - a.y * b.x);
            area += part;
            side += part * (a.x + b.x) / 3;
        }
        if (fabs(fabs(area) - 3.14159265358979) < 1e-9 && fabs(side / area - x) < 1e-9) return true;
    }
    return false;
}

static int winding(const Builder *out, Point p)
{
    int turns = 0;
    for (int i = 1; i < out->n; ++i) {
        Point a = out->v[i - 1].p, b = out->v[i].p;
        if (out->v[i].verb == MOVE || (a.y <= p.y) == (b.y <= p.y)) continue;
        if (a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x) > p.x) turns += b.y > a.y ? 1 : -1;
    }
    return turns;
}

// How far a point lies from a line of straight pieces.
static double away(const Builder *line, Point p)
{
    double best = 1e300;
    for (int i = 1; i < line->n; ++i) {
        Point a = line->v[i - 1].p, b = line->v[i].p;
        double x = b.x - a.x, y = b.y - a.y, size = x * x + y * y;
        double t = size > 0 ? fmin(1, fmax(0, ((p.x - a.x) * x + (p.y - a.y) * y) / size)) : 0;
        best = fmin(best, hypot(a.x + t * x - p.x, a.y + t * y - p.y));
    }
    return best;
}

static double next(unsigned *seed)
{
    *seed = *seed * 1103515245u + 12345u;
    return (*seed >> 8 & 0xffff) / 65536.;
}

int main(void)
{
    Builder line = {0}, out = {0};
    Dash *dash = mem_zero(1, sizeof *dash + 2 * sizeof(double));
    CHECK(dash);
    dash->lengths = (double *)(dash + 1);
    Pen pen = {.cap = 1, .width = 2, .miter = 10, .dash = dash};
    dash->n = 2;
    dash->period = dash->lengths[1] = 4;
    CHECK(vertex(&line, MOVE, 0, 0) && vertex(&line, LINE, 8, 0));
    CHECK(stroke_outline(&out, view_path(&line), IDENTITY, pen, .05));
    CHECK(starts(&out) == 3 && dot(&out, 0) && dot(&out, 4) && dot(&out, 8));
    dash->phase = 1;
    CHECK(stroke_outline(&out, view_path(&line), IDENTITY, pen, .05));
    CHECK(starts(&out) == 2 && dot(&out, 3) && dot(&out, 7));
    pen.cap = 2;
    CHECK(stroke_outline(&out, view_path(&line), IDENTITY, pen, .05));
    CHECK(starts(&out) == 2 && has(&out, 2, -1) && has(&out, 8, 1));
    pen.cap = 0;
    CHECK(stroke_outline(&out, view_path(&line), IDENTITY, pen, .05) && !out.n);
    line.n = 0;
    CHECK(rectangle(&line, 0, 0, 10, 10));
    dash->lengths[0] = 22;
    dash->period = 26;
    dash->phase = 0;
    CHECK(stroke_outline(&out, view_path(&line), IDENTITY, pen, .05));
    CHECK(!has(&out, -1, -1) && has(&out, 11, 11));
    dash->lengths[0] = 60;
    dash->period = 64;
    CHECK(stroke_outline(&out, view_path(&line), IDENTITY, pen, .05));
    // One outline: joins at three corners, and none where the dash starts.
    CHECK(starts(&out) == 1 && has(&out, 11, -1) && has(&out, 11, 11) && has(&out, -1, 11) && !has(&out, -1, -1) &&
          has(&out, 1, 9));
    pen.join = 2;
    CHECK(stroke_outline(&out, view_path(&line), IDENTITY, pen, .05));
    CHECK(starts(&out) == 7 && !has(&out, 11, 11));
    pen.join = 0;
    pen.dash = NULL;
    CHECK(stroke_outline(&out, view_path(&line), IDENTITY, pen, .05));
    CHECK(starts(&out) == 2 && has(&out, -1, -1) && has(&out, 1, 1) && has(&out, 11, -1) && has(&out, 9, 1));
    pen.dash = dash;
    // An out-and-back subpath needs the projecting square cap even
    // though its starting and ending points coincide.
    line.n = 0;
    CHECK(vertex(&line, MOVE, 0, 0) && vertex(&line, LINE, 10, 0) && vertex(&line, CLOSE, 0, 0));
    pen.cap = 2;
    CHECK(stroke_outline(&out, view_path(&line), IDENTITY, pen, .05));
    CHECK(has(&out, -1, -1) && has(&out, -1, 1));
    pen.cap = 0;
    line.n = 0;
    CHECK(rectangle(&line, 0, 0, 10, 10));
    dash->lengths[0] = 0;
    dash->lengths[1] = .00001;
    dash->period = .00001;
    CHECK(!stroke_outline(&out, view_path(&line), IDENTITY, pen, .05));
    line.n = 0;
    CHECK(vertex(&line, MOVE, 40, 100) && cubic(&line, (Point){40, 180}, (Point){160, 180}, (Point){160, 100}));
    CHECK(stroke_outline(&out, view_path(&line), IDENTITY, (Pen){.width = 30, .join = 1}, .01));
    for (int i = 0; i < out.n; ++i) CHECK(out.v[i].p.y >= 99.5);
    // The tip of a long miter depends on the exact tangent of the curve.
    line.n = 0;
    CHECK(vertex(&line, MOVE, 0, 0) && cubic(&line, (Point){0, 50}, (Point){50, 100}, (Point){100, 100}));
    CHECK(vertex(&line, LINE, 0, 90));
    CHECK(stroke_outline(&out, view_path(&line), IDENTITY, (Pen){.width = 10, .miter = 30}, .001));
    double miss = 1e300;
    for (int i = 0; i < out.n; ++i) miss = fmin(miss, hypot(out.v[i].p.x - 200.25, out.v[i].p.y - 105));
    CHECK(miss < .05);
    // With round joins and caps, the outline surrounds just the points which
    // are nearer to the line than its radius: long and short pieces, smooth
    // and sharp corners, open and closed.
    unsigned seed = 1;
    for (int n = 0; n < 400; ++n) {
        line.n = 0;
        double x = 20, y = 20, angle = 0, bend = n % 4 ? .3 : 6, step = n % 3 ? 1 : 6;
        CHECK(vertex(&line, MOVE, x, y));
        for (int i = 0; i < 30; ++i) {
            angle += (next(&seed) - .4) * bend;
            double len = next(&seed) * step;
            CHECK(vertex(&line, LINE, x += len * cos(angle), y += len * sin(angle)));
        }
        if (n & 1) CHECK(vertex(&line, CLOSE, 20, 20));
        double r = .2 + 4 * next(&seed);
        CHECK(stroke_outline(&out, view_path(&line), IDENTITY, (Pen){.width = 2 * r, .join = 1, .cap = 1}, .001));
        for (int i = 0; i < 400; ++i) {
            Point at = line.v[i % line.n].p;
            Point p = {at.x + (next(&seed) - .5) * 3 * r, at.y + (next(&seed) - .5) * 3 * r};
            double d = away(&line, p);
            if (fabs(d - r) > .002) CHECK((winding(&out, p) != 0) == (d < r));
        }
    }
    // Of a line with far more vertices than anybody can see few pieces are left, and they
    // cover the same places, also around flat ends and sharp corners.
    Builder fine = {0};
    for (int n = 0; n < 36; ++n) {
        double x = 20, y = 20, angle = 0, bend = n % 4 == 3 ? .3 : 0, noise = n % 4 ? 0 : 3;
        line.n = 0;
        CHECK(vertex(&line, MOVE, x, y));
        for (int i = 1; i < 400; ++i) {
            angle += bend * (next(&seed) - .5) + (i % 100 ? 0 : 6 * next(&seed));
            double way = angle + noise * (next(&seed) - .5);
            CHECK(vertex(&line, LINE, x += .02 * cos(way), y += .02 * sin(way)));
        }
        Pen any = {.width = .2 + (n % 5) * next(&seed), .join = n % 3, .cap = n / 3 % 3, .miter = 4};
        CHECK(stroke_outline(&fine, view_path(&line), IDENTITY, any, 1e-3));
        CHECK(stroke_outline(&out, view_path(&line), IDENTITY, any, .02));
        if (!noise && !bend) CHECK(out.n < 120);
        for (int i = 0; i < 100; ++i) {
            Point at = line.v[(i & 1 ? 0 : 390) + i % 10].p;
            Point p = {at.x + (next(&seed) - .5) * 1.5 * any.width, at.y + (next(&seed) - .5) * 1.5 * any.width};
            bool in = winding(&fine, p) != 0, edge = false;
            for (int k = 0; k < 8; ++k)
                edge |= (winding(&fine, (Point){p.x + .05 * cos(.785 * k), p.y + .05 * sin(.785 * k)}) != 0) != in;
            if (!edge) CHECK((winding(&out, p) != 0) == in);
        }
    }
    clear_path(&fine);
    // The dashes made for one part of a line are those which the whole line has.
    for (int n = 0; n < 300; ++n) {
        Builder part = {0};
        Arena arena = {0};
        Dashes laid;
        double angle = 6 * next(&seed), step = n % 4 ? 9 : 300, bend = n % 3 ? .5 : 6;
        line.n = 0;
        for (int i = 0; i < 60; ++i) {
            bool jump = !i || (n % 5 == 1 && i % 20 == 0);
            double x = i ? line.v[i - 1].p.x : 40, y = i ? line.v[i - 1].p.y : 40, len = next(&seed) * step;
            angle += (next(&seed) - .5) * bend + (hypot(x - 40, y - 40) > 150 ? 2 : 0);
            CHECK(vertex(&line,
                         jump                    ? MOVE
                         : i % 20 == 19 && n % 2 ? CLOSE
                                                 : LINE,
                         x + len * cos(angle), y + len * sin(angle)));
        }
        dash->n = 1 + n % 2;
        dash->lengths[0] = n % 7 ? .1 + 4 * next(&seed) : 0;
        dash->lengths[1] = .1 + 3 * next(&seed);
        dash->period = n % 2 ? dash->lengths[0] + dash->lengths[1] : 2 * dash->lengths[0];
        if (!(dash->period > 0)) continue;
        dash->phase = dash->period * next(&seed);
        Pen thin = {
            .width = n % 11 ? .1 + 2 * next(&seed) : 0, .cap = n % 3, .join = n / 3 % 3, .miter = 4, .dash = dash};
        Matrix m = {.8, .1 * (n % 4), .3, n % 2 ? -.9 : .9, 3, 4};
        Box in = {30 + 40 * next(&seed), 30 + 40 * next(&seed), 0, 0};
        in.x1 = in.x0 + 30;
        in.y1 = in.y0 + 24;
        CHECK(stroke_outline(&out, view_path(&line), m, thin, .01));
        CHECK(lay_dashes(&laid, &arena, view_path(&line), m, thin, .01) && dashes_in(&part, &laid, in));
        CHECK(part.n <= out.n);
        for (int i = 0; i < 1500; ++i) {
            Point p = {in.x0 + 30 * next(&seed), in.y0 + 24 * next(&seed)};
            CHECK((winding(&out, p) != 0) == (winding(&part, p) != 0));
        }
        reset(&arena);
        clear_path(&part);
    }
    // Without what is hidden, a long wide line still covers the same places
    // inside the clip, with far fewer pieces.
    Box clip = {5, 6.5, 91, 70};
    Builder all = {0};
    for (int n = 0; n < 60; ++n) {
        double x = 50, y = 40, r = 3.2 + (n % 3) * 6 * next(&seed);
        line.n = 0;
        CHECK(vertex(&line, MOVE, x, y));
        for (int i = 0; i < 1500; ++i) {
            if (n % 4 == 3) {
                x = 120 * next(&seed) - 10;
                y = i & 1 ? -5 : 90;
            } else {
                x = fmin(100, fmax(0, x + (next(&seed) - .5) * (n % 4 * 20 + 2)));
                y = fmin(80, fmax(0, y + (next(&seed) - .5) * (n % 4 * 20 + 2)));
            }
            CHECK(vertex(&line, LINE, x, y));
        }
        if (n % 5 == 1) CHECK(vertex(&line, CLOSE, 50, 40));
        Pen wide = {.width = 2 * r, .join = 1, .cap = 1};
        CHECK(stroke_in(&out, view_path(&line), IDENTITY, wide, .001, clip) &&
              stroke_outline(&all, view_path(&line), IDENTITY, wide, .001));
        CHECK(n % 4 != 3 || out.n < all.n / 3);
        for (int i = 0; i < 600; ++i) {
            Point p = {clip.x0 + (clip.x1 - clip.x0) * next(&seed), clip.y0 + (clip.y1 - clip.y0) * next(&seed)};
            double d = away(&line, p);
            if (fabs(d - r) > .01) CHECK((winding(&out, p) != 0) == (d < r) && (winding(&all, p) != 0) == (d < r));
        }
    }
    // The same for curves on a lattice. They get many vertices, of which only those
    // that anybody can see are left, also where the clip cuts the line in two.
    for (int n = 0; n < 60; ++n) {
        Point p[4] = {{0}};
        double r = 10 + 30 * next(&seed), size = 5 * (4 + n % 12);
        clip = (Box){60 * next(&seed), 60 * next(&seed), 0, 0};
        clip.x1 = clip.x0 + 30 + 100 * next(&seed);
        clip.y1 = clip.y0 + 30 + 100 * next(&seed);
        line.n = all.n = 0;
        for (int k = 0; k < 40; ++k) {
            p[0] = p[3];
            for (int i = k ? 1 : 0; i < 4; ++i)
                p[i] = (Point){80 + 5 * floor(size * (next(&seed) - .5) / 5),
                               80 + 5 * floor(size * (next(&seed) - .5) / 5)};
            if (!k) CHECK(vertex(&line, MOVE, p[0].x, p[0].y) && vertex(&all, MOVE, p[0].x, p[0].y));
            CHECK(cubic(&line, p[1], p[2], p[3]));
            for (int i = 1; i <= 200; ++i) {
                double t = i / 200., u = 1 - t, w[4] = {u * u * u, 3 * u * u * t, 3 * u * t * t, t * t * t}, x = 0,
                       y = 0;
                for (int j = 0; j < 4; ++j) {
                    x += w[j] * p[j].x;
                    y += w[j] * p[j].y;
                }
                CHECK(vertex(&all, LINE, x, y));
            }
        }
        CHECK(stroke_in(&out, view_path(&line), IDENTITY, (Pen){.width = 2 * r, .join = 1, .cap = 1}, .01, clip));
        for (int i = 0; i < 400; ++i) {
            Point at = all.v[(int)(all.n * next(&seed))].p;
            double angle = 6.28318530718 * next(&seed), far = r * (.8 + .4 * next(&seed));
            Point q = {at.x + far * cos(angle), at.y + far * sin(angle)};
            if (!(q.x > clip.x0 && q.x < clip.x1 && q.y > clip.y0 && q.y < clip.y1)) continue;
            double d = away(&all, q);
            if (fabs(d - r) > .05) CHECK((winding(&out, q) != 0) == (d < r));
        }
    }
    clear_path(&all);
    clear_path(&line);
    clear_path(&out);
    mem_free(dash);
    CHECK(!mem_used());
    puts("Dash checks passed");
    return 0;
}
