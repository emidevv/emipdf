// SPDX-License-Identifier: AGPL-3.0-or-later
#include "gradient.h"
#include <stdio.h>
#include <string.h>

#define CHECK(x)                                                    \
    do {                                                            \
        if (!(x)) {                                                 \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); \
            return 1;                                               \
        }                                                           \
    } while (0)
static bool load(Gradient *g, const char *dict)
{
    Lexer l = lexer((Bytes){(const Byte *)dict, strlen(dict)});
    return gradient_load(g, NULL, object(&l));
}

static bool same(double a, double b) { return fabs(a - b) < 1e-10; }

int main(void)
{
    Gradient g;
    Color c;
    CHECK(load(&g, "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [1 2 4 6]"
                   " /Domain [1 0] /Extend [true false] /Function << /FunctionType 2 /Domain [0 1]"
                   " /C0 [0 1 1] /C1 [1 0 1] /Range [0 .9 0 1 0 1] /N 2 >> >>"));
    CHECK(gradient_sample(&g, (Point){2.5, 4}, &c));
    CHECK(same(c.r, .25) && same(c.g, .75) && same(c.b, 1));
    CHECK(gradient_sample(&g, (Point){-2, -2}, &c) && same(c.r, .9));
    CHECK(!gradient_sample(&g, (Point){7, 10}, &c));
    CHECK(load(&g, "<< /ShadingType 2 /ColorSpace /DeviceGray /Coords [0 0 400 0]"
                   " /Domain [-1 1] /Function << /FunctionType 2 /Domain [-1 1]"
                   " /C0 [.9] /C1 [0] /N 1 >> >>"));
    CHECK(gradient_sample(&g, (Point){20, 0}, &c) && same(c.r, 1));
    CHECK(gradient_sample(&g, (Point){170, 0}, &c) && same(c.g, 1));
    CHECK(gradient_sample(&g, (Point){300, 0}, &c) && same(c.b, .45));
    CHECK(load(&g, "<< /ShadingType 3 /ColorSpace /DeviceGray /Coords [0 0 0 0 0 5]"
                   " /Domain [-2 2] /Function << /FunctionType 2 /Domain [-2 2]"
                   " /N 2 /C1 [.25] >> >>"));
    CHECK(gradient_sample(&g, (Point){1.25, 0}, &c) && same(c.b, .25));
    CHECK(!load(&g, "<< /ShadingType 2 /ColorSpace /DeviceGray /Coords [0 0 5 0]"
                    " /Function << /FunctionType 2 /Domain [-2 2] /N .5 >> >>"));
    CHECK(!load(&g, "<</ShadingType 3 /ColorSpace /DeviceGray /Coords [1 2 3 2 4 1]"
                    " /Function << /FunctionType 2 /Domain [0 1] /N 1 >> >>"));
    int samples = 0;
    for (int reverse = 0; reverse < 2; ++reverse) {
        char dict[512];
        snprintf(dict, sizeof dict,
                 "<</ShadingType 3 /ColorSpace /DeviceGray /Coords [%s]"
                 " /Extend [true true] /Function << /FunctionType 2 /Domain [0 1] /N 1 >> >>",
                 reverse ? "3 4 9 0 0 1" : "0 0 1 3 4 9");
        CHECK(load(&g, dict));
        for (int k = 0; k <= 120; ++k) {
            double t = (k - 10) * .01;
            for (int a = 0; a < 360; ++a) {
                double angle = a * acos(-1.) / 180, r = 1 + 8 * t;
                Point p = {3 * t + r * cos(angle), 4 * t + r * sin(angle)};
                double v = fmax(0, fmin(1, reverse ? 1 - t : t));
                CHECK(gradient_sample(&g, p, &c));
                CHECK(same(c.r, v) && same(c.g, v) && same(c.b, v));
                ++samples;
            }
        }
    }
    printf("Axial checks and %d radial samples passed\n", samples);
    return 0;
}
