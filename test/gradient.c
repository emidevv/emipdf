// SPDX-License-Identifier: AGPL-3.0-or-later
#include "gradient.h"
#include "tint.h"
#include <stdarg.h>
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

static void write(Buffer *b, const char *format, ...)
{
    char text[4096];
    va_list v;
    va_start(v, format);
    append(b, text, (size_t)vsnprintf(text, sizeof text, format, v), SIZE_MAX);
    va_end(v);
}

// A file with these programs as functions of `m` inputs, and an object behind them.
static File *program_file(Buffer *b, const char *const *program, const int *m, const int *n, int count, const char *last)
{
    size_t place[32], start;
    int pages;
    b->len = 0;
    write(b, "%%PDF-1.7\n");
    for (int i = 0; i <= count + 2; ++i) {
        place[i] = b->len;
        write(b, "%d 0 obj\n", i + 1);
        if (i < count) {
            write(b, "<< /FunctionType 4 /Domain [");
            for (int k = 0; k < m[i]; ++k) write(b, "0 1 ");
            write(b, "] /Range [");
            for (int k = 0; k < n[i]; ++k) write(b, "0 1 ");
            write(b, "] /Length %d >>\nstream\n%s\nendstream", (int)strlen(program[i]), program[i]);
        } else if (i == count) write(b, "%s", last);
        else if (i == count + 1) write(b, "<< /Type /Catalog /Pages %d 0 R >>", i + 2);
        else write(b, "<< /Type /Pages /Count 1 /Kids [<< /Type /Page /MediaBox [0 0 9 9] >>] >>");
        write(b, "\nendobj\n");
    }
    start = b->len;
    write(b, "xref\n0 %d\n0000000000 65535 f \n", count + 4);
    for (int i = 0; i <= count + 2; ++i) write(b, "%010d 00000 n \n", (int)place[i]);
    write(b, "trailer\n<< /Size %d /Root %d 0 R >>\nstartxref\n%d\n%%%%EOF\n", count + 4, count + 2, (int)start);
    return file_open(bytes(b), NULL, &pages);
}

// Many points at once have the colours that each has by itself.
static int check_rows(void)
{
    static const char *const program[] = {
        "{2 copy mul 3 1 roll add 2 div}",                                                        // 1, two to two
        "{dup mul exch 9 mul cvi 5 xor 16 div add 2 div}",                                        // 2, two to one
        "{dup .5 gt {1 exch sub} if dup 360 mul sin abs}",                                        // 3, one to two
        "{3 copy add add 3 div 4 1 roll dup .5 gt {exch} if sub abs dup .3 mul}",                 // 4, three to four
        "{dup 100 mul cvi 7 mod 7 div exch dup dup mul 1 index 4 1 roll exch 3 1 roll exch pop}",  // 5, one to three
        "{2 copy sub abs}"  // 6, two to three
    };
    static const int m[] = {2, 2, 1, 3, 1, 2}, n[] = {2, 1, 2, 4, 3, 3};
    static const struct {
        int inputs;
        const char *shading;
    } way[] = {
        {2, "/ColorSpace [/DeviceN [/A /B] /DeviceRGB 6 0 R] /Function 1 0 R"},
        {2, "/ColorSpace /DeviceGray /Function 2 0 R"},
        {2, "/ColorSpace /DeviceRGB /Function [2 0 R 2 0 R 2 0 R]"},
        {2, "/ColorSpace /DeviceCMYK /Function [2 0 R 2 0 R 2 0 R 2 0 R]"},
        {2, "/ColorSpace [/Separation /S /DeviceRGB 5 0 R] /Function 2 0 R"},
        {2, "/ColorSpace [/DeviceN [/A /B /C] /DeviceCMYK 4 0 R] /Function [2 0 R 2 0 R 2 0 R]"},
        {1, "/ColorSpace [/Separation /S /DeviceRGB 5 0 R] /Function << /FunctionType 2 /Domain [0 1] /N 1.5 >>"},
        {1, "/ColorSpace /DeviceRGB /Function << /FunctionType 3 /Domain [0 1] /Bounds [.2 .7] /Encode [0 1 1 0 .3 .9]"
            " /Functions [5 0 R << /FunctionType 2 /Domain [0 1] /N 2 /C0 [0 1 0] /C1 [1 0 .5] >> 5 0 R] >>"},
        {1, "/ColorSpace /DeviceRGB /Function << /FunctionType 3 /Domain [0 1] /Bounds [.5] /Encode [0 1 0 1]"
            " /Range [.1 .9 0 .5 0 1] /Functions [5 0 R 5 0 R] >>"},
    };
    enum { ROW = 3000 };
    static double at[2][ROW];
    static float rows[ROW][4];
    Buffer b = {0};
    int compared = 0;
    for (int i = 0; i < ROW; ++i) {
        at[0][i] = i * 7919 % ROW / (double)ROW;
        at[1][i] = i * 104729 % 1009 / 1009.;
    }
    for (int i = 0; i < (int)(sizeof way / sizeof *way); ++i) {
        char text[1024];
        snprintf(text, sizeof text, "<< /ShadingType %d %s >>", 3 - way[i].inputs, way[i].shading);
        File *f = program_file(&b, program, m, n, 6, text);
        CHECK(f);
        Arena arena = {0};
        Tint t;
        Obj d = resolve(f, (Obj){.kind = REF, .id = 7});
        CHECK(tint_load(&t, &arena, f, d, way[i].inputs));
        tint_translate(&t, &arena);
        for (int count = 1; count <= ROW; count = count * 3 + 1) {
            Registers *bank = tint_bank(&t);
            CHECK(bank);
            CHECK(tint_row(&t, bank, (const double *[]){at[0], at[1]}, count, rows));
            for (int k = 0; k < count; ++k) {
                float one[3];
                CHECK(tint_try(&t, (double[]){at[0][k], at[1][k]}, one));
                CHECK(!memcmp(one, rows[k], sizeof one));
                ++compared;
            }
            registers_drop(bank);
        }
        reset(&arena);
        file_close(f);
    }
    discard(&b);
    CHECK(mem_used() == 0);
    printf("%d colours of rows are those of single points\n", compared);
    return 0;
}

// Tables of functions with many jumps, against means over the same places taken from the function itself.
static int check_curves(void)
{
    static const char *const program[] = {
        "{1000 mul cvi dup 37 mul 101 mod 101 div exch dup 3 mod 2 div exch 7 xor 1024 div}",
        "{dup .3 gt {.25} {.75} ifelse exch dup 700 mul sin abs exch dup .3 gt exch .3001 lt and {1} {0} ifelse}",
        "{40 mul dup cvi sub dup dup dup mul exch dup .5 lt exch 1 exch sub exch {pop 0} if}",
    };
    static const int m[] = {1, 1, 1}, n[] = {3, 3, 3};
    const bool extend[] = {true, true};
    Buffer b = {0};
    for (int i = 0; i < 3; ++i) {
        char text[256];
        snprintf(text, sizeof text, "<< /ShadingType 2 /ColorSpace /DeviceRGB /Function %d 0 R >>", i + 1);
        File *f = program_file(&b, program, m, n, 3, text);
        CHECK(f);
        Arena arena = {0};
        Tint t;
        Curve c;
        CHECK(tint_load(&t, &arena, f, resolve(f, (Obj){.kind = REF, .id = 4}), 1));
        tint_translate(&t, &arena);
        CHECK(curve_build(&c, &arena, &t, 0, 1, NULL));
        for (int k = 0; k < 200; ++k) {
            enum { FINE = 20000 };
            const double middle = (k * 37 % 200 + .5) / 200, half = k % 3 ? .0011 : .0211;
            double sum[3] = {0};
            float mean[4], one[3];
            for (int j = 0; j < FINE; ++j) {
                CHECK(tint_try(&t, (double[]){middle + half * ((2 * j + 1.) / FINE - 1)}, one));
                for (int h = 0; h < 3; ++h) sum[h] += one[h];
            }
            if (middle - half < 0 || middle + half > 1) continue;
            curve_mean(&c, middle, half, 0, extend, mean);
            for (int h = 0; h < 3; ++h) CHECK(fabs(mean[h] - sum[h] / FINE) < .0015);
        }
        reset(&arena);
        file_close(f);
    }
    discard(&b);
    CHECK(mem_used() == 0);
    printf("Means of functions with jumps are right\n");
    return 0;
}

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
    return check_rows() || check_curves();
}
