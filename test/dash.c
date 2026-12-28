// SPDX-License-Identifier: AGPL-3.0-or-later
#include "dash.h"
#include <stdio.h>
#include <string.h>

#define CHECK(x)                                                    \
    do {                                                            \
        if (!(x)) {                                                 \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); \
            return 1;                                               \
        }                                                           \
    } while (0)

static Dash *pulse(double length, double on, double phase)
{
    Dash *d = mem_new(1, sizeof *d + 2 * sizeof(double));
    if (d) {
        *d = (Dash){.n = 2, .phase = phase, .period = length, .duty = on / length, .lengths = (double *)(d + 1)};
        d->lengths[0] = on;
        d->lengths[1] = length - on;
    }
    return d;
}

int main(void)
{
    Vertex line[] = {{{0, 2}, MOVE}, {{24, 2}, LINE}};
    Dash *red = pulse(.0001, .00005, 0), *blue = pulse(.0001, .00005, .00005);
    CHECK(red && blue);
    Draw a = {
        .kind = STROKE, .path = {line, 2}, .pen = {.width = 2, .dash = red}, .ink = {.alpha = 1, .color = {1, 0, 0}}};
    Draw b = a;
    b.ink.color = (Color){0, 0, 1};
    b.pen.dash = blue;
    Placed ops[] = {{&a, IDENTITY, IDENTITY, {0, 0, 24, 4}}, {&b, IDENTITY, IDENTITY, {0, 0, 24, 4}}};
    Byte samples[24 * 4 * 3];
    Frame im = {.w = 24, .h = 4, .data = samples};
    for (int pass = 0; pass < 2; ++pass) {
        memset(samples, 255, sizeof samples);
        if (pass) blue->phase = 0;
        CHECK(fine_dash(ops) && fine_dash(ops + 1) && dash_paint(NULL, &im, ops, 2, false));
        for (int j = 0; j < 24 * 4; ++j) {
            Byte *p = samples + j * 3;
            if (j >= 24 && j < 72) {
                CHECK(abs(p[0] - 128) <= 1 && abs(p[1] - (pass ? 128 : 0)) <= 1 && abs(p[2] - (pass ? 255 : 128)) <= 1);
            } else CHECK(p[0] == 255 && p[1] == 255 && p[2] == 255);
        }
    }
    // Coincident marks of different opacity share the same 50% of
    // each pixel. This also distinguishes group opacity from dilution.
    a.ink.alpha = .75;
    b.ink.alpha = .5;
    memset(samples, 255, sizeof samples);
    CHECK(fine_dash(ops) && fine_dash(ops + 1) && dash_paint(NULL, &im, ops, 2, false));
    for (int x = 0; x < 24; ++x) {
        Byte *p = samples + 3 * (24 + x);
        CHECK(abs(p[0] - channel(.75)) <= 1 && abs(p[1] - channel(.5625)) <= 1 && abs(p[2] - channel(.8125)) <= 1);
    }
    a.ink.alpha = b.ink.alpha = 1;
    mem_free(blue);
    mem_free(red);
    // Compare the boundary primitive with explicit finite interval sums.
    for (int j = 1; j <= 61; ++j) {
        double period = .0626 + j * .00157, on = period * .29;
        double phase = fmod(j * .0141, period);
        red = pulse(period, on, phase);
        CHECK(red);
        a.pen.dash = red;
        memset(samples, 255, sizeof samples);
        CHECK(fine_dash(ops) && dash_paint(NULL, &im, ops, 1, false));
        for (int x = 0; x < 24; ++x) {
            double length = 0;
            for (double t = -phase; t < x + 1; t += period) length += fmax(0, fmin(x + 1, t + on) - fmax(x, t));
            CHECK(abs(samples[3 * (24 + x) + 1] - channel(1 - length)) <= 1);
        }
        mem_free(red);
    }
    double periods[] = {.249, .251, .273, .30, .37, .40, .405, .49, .5};
    for (size_t j = 0; j < sizeof periods / sizeof *periods; ++j) {
        double period = periods[j], on = period * .4, phase = period * .34;
        a.pen.dash = red = pulse(period, on, phase);
        CHECK(red);
        a.ink.alpha = .25 * (j % 4 + 1);
        memset(samples, 160, sizeof samples);
        CHECK(fine_dash(ops) && dash_paint(NULL, &im, ops, 1, false));
        for (int x = 0; x < 24; ++x) {
            double length = 0;
            for (double t = -phase; t < x + 1; t += period) length += fmax(0, fmin(x + 1, t + on) - fmax(x, t));
            double f = length * a.ink.alpha;
            Byte *p = samples + 3 * (24 + x);
            CHECK(fabs(p[0] - 160 - 95 * f) <= 1 && fabs(p[1] - 160 * (1 - f)) <= 1);
        }
        mem_free(red);
    }
    // More than 32 paths at the same pixel. The separate paints
    // each have an integer number of cycles across the pixel.
    Vertex crossing[2 * 80];
    Dash *many[80];
    Draw paint[80];
    Placed layer[80];
    for (int i = 0; i < 80; ++i) {
        double period = 1. / (i % 12 + 4);  // coarse enough for the exact partition
        many[i] = pulse(period, period * .02, period * .43);
        CHECK(many[i]);
        paint[i] = a;
        paint[i].pen.dash = many[i];
        paint[i].ink.alpha = .75;
        layer[i] = ops[0];
        layer[i].draw = paint + i;
        // A fan of distinct directions through the pixel centre.
        double dx = 4 * cos(i * .038), dy = 4 * sin(i * .038);
        crossing[2 * i] = (Vertex){{.5 - dx, 1.5 - dy}, MOVE};
        crossing[2 * i + 1] = (Vertex){{.5 + dx, 1.5 + dy}, LINE};
    }
    Dash *fine = pulse(.00001, .0000002, .000001);
    CHECK(fine);
    for (int count = 33; count <= 80; count += 21) {
        memset(samples, 255, sizeof samples);
        CHECK(dash_paint(NULL, &im, layer, count, false));
        double clear = pow(1 - .02 * .75, count);
        CHECK(abs(samples[3 * 24 + 1] - channel(clear)) <= 1);
        // A single stroke uses its opacity just once, even at a
        // crowded intersection of many subpaths.
        Draw one = paint[0];
        one.pen.dash = fine;
        one.path = (Path){crossing, 2 * count};
        Placed placed = ops[0];
        placed.draw = &one;
        memset(samples, 255, sizeof samples);
        CHECK(dash_paint(NULL, &im, &placed, 1, false));
        clear = 1 - .75 * (1 - pow(1 - .02, count));
        CHECK(abs(samples[3 * 24 + 1] - channel(clear)) <= 1);
    }
    mem_free(fine);
    for (int i = 0; i < 80; ++i) mem_free(many[i]);
    a.ink.alpha = 1;
    // An L with eight cycles per pixel. The inside corner sees two
    // orthogonal half-periods, so the union covers 3/4 of its pixel.
    // The outside corner is painted only when a dash straddles the turn.
    Vertex elbow[] = {{{2, 2}, MOVE}, {{10, 2}, LINE}, {{10, 4}, LINE}};
    a.path = (Path){elbow, 3};
    a.pen.miter = 10;
    for (int join = 0; join < 3; ++join)
        for (int on = 0; on <= 1; ++on) {
            red = pulse(.125, .0625, on ? .03125 : .09375);
            CHECK(red);
            a.pen.join = join;
            a.pen.dash = red;
            memset(samples, 255, sizeof samples);
            CHECK(fine_dash(ops) && dash_paint(NULL, &im, ops, 1, false));
            double outside = !on ? 0 : join == 0 ? 1 : join == 1 ? acos(-1.) / 4 : .5;
            CHECK(abs(samples[3 * (24 + 10) + 1] - channel(1 - outside)) <= 1);
            CHECK(abs(samples[3 * (48 + 9) + 1] - 64) <= 1);
            CHECK(abs(samples[3 * (24 + 9) + 1] - 128) <= 1);
            CHECK(abs(samples[3 * (48 + 10) + 1] - 128) <= 1);
            mem_free(red);
        }
    Vertex loop[] = {{{2, 2}, MOVE}, {{10, 2}, LINE}, {{10, 5}, LINE}, {{2, 5}, LINE}, {{2, 2}, CLOSE}};
    a.path = (Path){loop, 5};
    a.pen.join = 0;
    a.pen.dash = red = pulse(.125, .0625, .03125);
    CHECK(red);
    memset(samples, 255, sizeof samples);
    CHECK(fine_dash(ops) && dash_paint(NULL, &im, ops, 1, false));
    CHECK(samples[3 * (24 + 1) + 1] == 255 && samples[3 * (24 + 10) + 1] == 0);
    mem_free(red);
    CHECK(!mem_used());
    puts("Dash phases, opacity, six dense crossings and 1680 interval integrals passed");
    return 0;
}
