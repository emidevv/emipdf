// SPDX-License-Identifier: AGPL-3.0-or-later
#include "func.h"
#include <stdio.h>
#include <string.h>

#define CHECK(x)                                                    \
    do {                                                            \
        if (!(x)) {                                                 \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); \
            return 1;                                               \
        }                                                           \
    } while (0)
static Function *compile(const char *s)
{
    const double domain[4] = {0, 500000, 0, 500000};
    const double range[6] = {-1e20, 1e20, -1e20, 1e20, -1e20, 1e20};
    return function_compile((Bytes){(const Byte *)s, strlen(s)}, domain, range);
}
static int check_function(const char *s, int mode)
{
    Function *f = compile(s);
    CHECK(f);
    Registers *reg = registers_new(f);
    CHECK(reg && (uintptr_t)reg % 32 == 0);
    double x[FUNC_LANES], y[FUNC_LANES], out[FUNC_LANES][3];
    for (int k = 0; k < FUNC_LANES; ++k) {
        x[k] = k * 973.125;
        y[k] = 100000 - k * 181.5;
    }
    CHECK(evaluate(f, reg, x, y, FUNC_LANES, out));
    // Exercise every possible SIMD tail and compare with the full batch.
    double tail[FUNC_LANES][3];
    for (int n = 1; n <= 17; ++n) {
        CHECK(evaluate(f, reg, x, y, n, tail));
        CHECK(!memcmp(out, tail, (size_t)n * sizeof *tail));
    }
    for (int k = 0; k < FUNC_LANES; ++k) {
        double a = x[k], b = y[k], *r = out[k];
        unsigned u = (unsigned)a, v = (unsigned)b;
        switch (mode) {
        case 0: CHECK(r[0] == a && r[1] == b && r[2] == (a < b ? a - b : b - a)); break;
        case 1: CHECK(r[0] == ((u ^ v) & 127) && r[1] == v * 1234 % 701 && r[2] == (u + v) % 256); break;
        case 2:
            CHECK(fabs(r[0] - sin(a * (3.14159265358979323846 / 180))) < 2e-12);
            CHECK(fabs(r[1] - cos(b * (3.14159265358979323846 / 180))) < 2e-12);
            CHECK(r[2] == fabs(a * b));
            break;
        case 3: CHECK(r[0] == a && r[1] == (b > 90000 ? b - 1 : b) && r[2] == 1); break;
        case 5: CHECK(r[0] == a * a && r[1] == (int)(b + 1) / 7 && r[2] == u % (v + 1)); break;
        case 41: CHECK(r[0] == 0 && r[1] == 0 && r[2] == 1e20); break;
        case 6: CHECK(r[0] == 270 && r[1] == -4 && r[2] == 1); break;
        case 7: CHECK(r[0] == 0 && r[1] == 0 && r[2] == -2147483648.); break;
        case 8: CHECK(r[0] == -3 && r[1] == 8 && r[2] == 8); break;
        case 9:
            CHECK(r[0] == (u ? 35000 / u : 0));
            CHECK(r[1] == (u ? 62719 % u : 0));
            CHECK(r[2] == (u ? 1 : 7));
            break;
        case 10: {
            uint64_t z = (uint64_t)u * u + v;
            CHECK(r[0] == z % 65521 && r[1] == (double)z && r[2] == z / 701);
            break;
        }
        case 11: {
            uint64_t z = (uint64_t)(u % 65521) * (u % 65521) + v % 65521;
            CHECK(r[0] == z % 65521 && r[1] == (double)z && r[2] == z / 701);
            break;
        }
        case 12:
            CHECK(r[0] == (((u << 3) & 524287) ^ v));
            CHECK(r[1] == (u % 509 + v % 503) % 509);
            CHECK(r[2] == (53 * u + v) % 9973);
            break;
        case 13: {
            double z = (b * .5 - a * .25) + .125;
            CHECK(r[0] == a && r[1] == b && r[2] == (fabs(a) < 50000 ? z + 2.5 : z));
            break;
        }
        case 14:
            CHECK(fabs(r[0] - log(b + .001)) < 1e-14);
            CHECK(fabs(r[1] - log(a * .03 + .0007)) < 1e-14);
            CHECK(r[2] == r[0] + r[1]);
            break;
        case 15:
        case 16: {
            int width = (int)(v % 4), shift = mode == 15 ? (int)u - 123456 : -7;
            double source[] = {a, b, a * b};
            for (int i = 0; i < 3; ++i) {
                int dest = i;
                if (i >= 3 - width) dest = 3 - width + ((i - 3 + width + shift) % width + width) % width;
                CHECK(r[dest] == source[i]);
            }
            break;
        }
        case 17:
        case 18: {
            unsigned sq = (u % 509) * (u % 509), z = v % 509 + sq, t = (z + 73) % 509;
            CHECK(r[0] == (mode == 17 ? z : v % 509 + 73));
            CHECK(r[1] == (mode == 17 ? t : sq) && r[2] == t);
            break;
        }
        case 19: {
            // The loss of low bits can change which arm is taken.
            double lost = (a + 0x1p53) - 0x1p53 - a;
            CHECK(r[0] == a && r[1] == b && r[2] == (lost > .25));
            break;
        }
        case 20: CHECK(r[0] == a && r[1] == b && r[2] == 29); break;
        case 21:
        case 22: {
            unsigned multiplier = mode == 21 ? 65500 : 1200;
            uint64_t z = (uint64_t)(u % 65535) * multiplier + 97 + v % 65535;
            CHECK(r[0] == v % 65535 && r[1] == z % 65521 && r[2] == r[0]);
            break;
        }
        case 23:
        case 24:
        case 25:
        case 26: {
            unsigned l = u % 65535, h = v % 65535, z;
            if (mode == 23) z = ((l << 7) | ((h & 12345) >> 9)) & 65535;
            else if (mode == 24) z = (((l >> 8) ^ ((h & 255) << 8)) + 13) & 65535;
            else if (mode == 25) {
                unsigned t = h ^ ((h << 7) & 65535);
                z = ((t ^ (t >> 11)) + 77) & 65535;
            } else {
                unsigned t = h ^ (h >> 6);
                z = t ^ (t << 3);
            }
            CHECK(r[0] == l && r[1] == h && r[2] == z);
            break;
        }
        case 27:
        case 28: {
            unsigned index = mode == 27 ? (unsigned)(a * b / 500000) : (unsigned)ceil(fabs(a - 100000));
            CHECK(r[0] == a && r[1] == b && r[2] == (index % 2 ? a : b));
            break;
        }
        case 29:
            for (int j = 0; j < 83; ++j) {
                double old = a;
                a = .25 * a + .75 * b;
                b = fabs(.625 * old - .375 * b);
                if (b > 1) b = .5 * b + 1;
            }
            CHECK(r[0] == a && r[1] == b && r[2] == a - b);
            break;
        case 30:
            for (int j = 0; j < 18; ++j) {
                double old = a;
                a = ((int)(b * (7 + 2 * j)) % 2) ? (a + b) * .5 : b;
                b = old;
            }
            CHECK(r[0] == a && r[1] == b && r[2] == fabs(a - b));
            break;
        case 31: CHECK(r[0] == a && r[1] == b && r[2] == a - b * (a * b)); break;
        case 32: CHECK(r[0] == a && r[1] == b && r[2] == (a - b) * b * a); break;
        case 33: CHECK(r[0] == a && r[1] == b && r[2] == a - (b - b * .125) * .03125); break;
        case 34: CHECK(r[0] == a && r[1] == b && r[2] == fabs(a * (-b)) + .125); break;
        case 35: CHECK(r[0] == a && r[1] == a * b && r[2] == a * b - (a * b) * b); break;
        case 36:
        case 37:
        case 38: {
            int divisor = (int)(b * 7) % 3 - (mode == 38);
            if (divisor) b *= mode == 37 ? 3 % divisor : 1 / divisor;
            if ((int)b % 2) b = (a + b) * .5;
            CHECK(r[0] == a && r[1] == b && r[2] == fabs(a - b));
            break;
        }
        case 39:
        case 40: {
            int divisor = (int)b % 11 - 5;
            int factor = divisor ? (mode == 39 ? 23 / divisor : 23 % divisor) : 0;
            if (factor % 2) b = (a + b) * .5;
            CHECK(r[0] == a && r[1] == b && r[2] == fabs(a - b));
            break;
        }
        case 4: CHECK(r[0] == (u << 3) && r[1] == (v >> 4) && fabs(r[2] - log((v >> 4) + 1.)) < 1e-14); break;
        }
    }
    registers_drop(reg);
    function_drop(f);
    return 0;
}
// A loop hands its live coordinates to another loop with an additional
// stop condition. The final predicate is also the condition of a single
// counter increment. Check the observer at that boundary lane by lane.
static int check_resume(void)
{
    static const char step[] = "2 copy dup mul exch dup mul add 4 lt { 2 copy mul 1.625 mul 3 1 roll "
                               "dup mul exch dup mul exch sub abs 4 index add exch 3 index add "
                               "3 -1 roll 1 add 3 1 roll } if ";
    static const char test[] = "2 copy 91 mul sin exch 117 mul sin mul .71 gt { exch pop 19 exch } if ";
    enum { START = 61, TOTAL = 140 };
    char program[TOTAL * (sizeof step + sizeof test) + 64] = "{ 0 0 0 ";
    for (int j = 0; j < TOTAL; ++j) {
        strcat(program, step);
        if (j >= START) strcat(program, test);
    }
    strcat(program, "pop pop 3 1 roll pop pop dup dup }");
    const double domain[4] = {-1, 1, -1, 1}, range[6] = {0, TOTAL, 0, TOTAL, 0, TOTAL};
    Function *f = function_compile((Bytes){(const Byte *)program, strlen(program)}, domain, range);
    CHECK(f);
    Registers *reg = registers_new(f);
    CHECK(reg);
    double a[FUNC_LANES], b[FUNC_LANES], out[FUNC_LANES][3];
    for (int i = 0; i < FUNC_LANES; ++i) {
        a[i] = (i % 16 - 8) * .047;
        b[i] = (i / 16 - 8) * .041;
    }
    CHECK(evaluate(f, reg, a, b, FUNC_LANES, out));
    for (int i = 0; i < FUNC_LANES; ++i) {
        const double rad = 3.14159265358979323846 / 180;
        double x = 0, y = 0;
        int n = 0;
        for (int j = 0; j < TOTAL; ++j) {
            if (x * x + y * y < 4) {
                double old = x;
                x = fabs(x * x - y * y) + a[i];
                y = (old * y) * 1.625 + b[i];
                ++n;
            }
            if (j >= START && sin(y * 91 * rad) * sin(x * 117 * rad) > .71) x = 19;
        }
        CHECK(out[i][0] == n && out[i][1] == n && out[i][2] == n);
    }
    registers_drop(reg);
    function_drop(f);
    return 0;
}
// Alternate quadratic and affine maps, including singular changes of basis,
// pure squares, and an independent choice of addition or XOR for each mask.
// Compare with ordinary integer arithmetic before converting to colors.
static uint32_t next_word(uint32_t *s)
{
    *s = *s * 1664525u + 1013904223u;
    return *s;
}

static int check_chains(void)
{
    static const unsigned modulus[] = {3,   23,   63,   255,   719,   1021, 1729,  3003,  4093,  4095,  2,
                                       128, 2048, 8192, 32768, 65536, 4097, 13219, 32767, 50000, 65521, 65535};
    static const int sizes[] = {1, 7, 9, 16, 17, 31, 45, 63, 64, 65, 123, 128, 131, 193, 253, 256};
    uint32_t state = 72887;
    const double domain[] = {0, 32767, 0, 32767};
    const double range[] = {0, 65535, 0, 65535, 0, 131070};
    for (size_t t = 0; t < sizeof modulus / sizeof *modulus; ++t) {
        unsigned m = modulus[t];
        bool masked = !(m & (m - 1)) && m <= 32768;
        for (int pattern = 0; pattern < 8; ++pattern) {
            double a[FUNC_LANES], b[FUNC_LANES], out[FUNC_LANES][3];
            uint64_t x[FUNC_LANES], y[FUNC_LANES];
            for (int i = 0; i < FUNC_LANES; ++i) {
                a[i] = x[i] = next_word(&state) >> 17;
                b[i] = y[i] = next_word(&state) >> 17;
            }
            int steps = 137 + pattern;
            char s[12000] = "{ cvi exch cvi exch ";
            size_t n = strlen(s);
            for (int j = 0; j < steps; ++j) {
                bool square = pattern == 0 || (pattern == 1   ? j % 3 == 2
                                               : pattern == 2 ? j % 4 != 0
                                                              : next_word(&state) >> 31);
                bool use_xor = masked && pattern != 1 && (next_word(&state) >> 31);
                if (pattern >= 6) {
                    square = false;
                    use_xor = masked && pattern == 7 && j == steps / 2;
                }
                unsigned k = next_word(&state) % m + 1, bias = next_word(&state) % m;
                char term[32];
                if (square) strcpy(term, "dup");
                else snprintf(term, sizeof term, "%u", k);
                // Move the bias across either addition, omit it,
                // or put it first. XOR must keep its grouping.
                char step[90];
                const char *combine = use_xor ? "xor" : "add";
                if (pattern == 5 && j % 4 == 0) {
                    bias = 0;
                    snprintf(step, sizeof step, "dup %s mul 3 2 roll %s", term, combine);
                } else if (pattern == 5 && !use_xor && j % 4 == 1)
                    snprintf(step, sizeof step, "exch %u add 1 index %s mul add", bias, term);
                else if (pattern == 5 && !use_xor && j % 4 == 2)
                    snprintf(step, sizeof step, "dup %s mul 3 -1 roll add %u add", term, bias);
                else
                    snprintf(step, sizeof step, "dup %s mul %u add 3 %s roll %s", term, bias, j & 1 ? "-1" : "2",
                             combine);
                int bytes = snprintf(s + n, sizeof s - n, "%s %u %s ", step, masked && j & 2 ? m - 1 : m,
                                     masked && j & 2 ? "and" : "mod");
                CHECK(bytes > 0 && (size_t)bytes < sizeof s - n);
                n += (size_t)bytes;
                for (int i = 0; i < FUNC_LANES; ++i) {
                    uint64_t z = y[i] * (square ? y[i] : k) + bias;
                    z = use_xor ? x[i] ^ z : x[i] + z;
                    x[i] = y[i];
                    y[i] = z % m;
                }
            }
            CHECK(n + 16 < sizeof s);
            strcpy(s + n, "2 copy add }");
            Function *f = function_compile((Bytes){(const Byte *)s, strlen(s)}, domain, range);
            CHECK(f);
            Registers *reg = registers_new(f);
            CHECK(reg);
            for (size_t j = 0; j < sizeof sizes / sizeof *sizes; ++j) {
                CHECK(evaluate(f, reg, a, b, sizes[j], out));
                for (int i = 0; i < sizes[j]; ++i) {
                    CHECK(out[i][0] == x[i] && out[i][1] == y[i] && out[i][2] == x[i] + y[i]);
                }
            }
            registers_drop(reg);
            function_drop(f);
        }
    }
    return 0;
}

// Literal shifts and missing shifts are as invariant as input registers.
// Observe both final coordinates, including the sign of a zero, as well as
// the escape count. The coefficient is applied after the product.
static int check_quadratic(void)
{
    static const char *offset[] = {"", " .125 add", " -.375 add"};
    static const double shift[] = {-0., .125, -.375};
    const double domain[] = {-3, 3, -3, 3};
    const double range[] = {-20, 20, -20, 20, 0, 1000};
    for (int c = 0; c < 3; ++c) {
        char program[30000] = "{ 0 ";
        int steps = 171 + 2 * c;
        size_t n = strlen(program);
        for (int i = 0; i < steps; ++i) {
            int k = snprintf(program + n, sizeof program - n,
                             "2 index dup mul 2 index dup mul 2 copy add 4 lt "
                             "{ sub%s 4 1 roll 3 1 roll mul 1.8125 mul%s exch 1 add } "
                             "{ pop pop } ifelse ",
                             offset[c], offset[(c + 1) % 3]);
            CHECK(k > 0 && (size_t)k < sizeof program - n);
            n += (size_t)k;
        }
        CHECK(n + 2 < sizeof program);
        strcpy(program + n, "}");
        Function *f = function_compile((Bytes){(const Byte *)program, n + 1}, domain, range);
        CHECK(f);
        Registers *reg = registers_new(f);
        double x[FUNC_LANES], y[FUNC_LANES], out[FUNC_LANES][3];
        for (int i = 0; i < FUNC_LANES; ++i) {
            x[i] = (i % 16 - 8) * .25;
            y[i] = (i / 16 - 8) * .1875;
        }
        CHECK(reg && evaluate(f, reg, x, y, FUNC_LANES, out));
        for (int i = 0; i < FUNC_LANES; ++i) {
            double u = x[i], v = y[i];
            int j = 0;
            while (j < steps && u * u + v * v < 4) {
                double old = u;
                u = (u * u - v * v) + shift[c];
                v = (old * v) * 1.8125 + shift[(c + 1) % 3];
                ++j;
            }
            CHECK(!memcmp(&u, &out[i][0], sizeof u) && !memcmp(&v, &out[i][1], sizeof v));
            CHECK(out[i][2] == j);
        }
        registers_drop(reg);
        function_drop(f);
    }
    return 0;
}

// Identical tests can safely resume at the same stack height. Two
// different coordinates or thresholds must still be checked separately:
// a point can leave one more value then, below the results.
static int check_paths(void)
{
    static const char *program[] = {"{ dup .5 ge {2} {1} ifelse copy dup .5 ge {mul} if }",
                                    "{ 1 index .5 ge {2} {1} ifelse copy dup .5 ge {mul} if }",
                                    "{ dup .25 ge {2} {1} ifelse copy dup .5 ge {mul} if }",
                                    "{ dup .5 ge {true} {7} ifelse 1 index .5 ge "
                                    "{not {0} {1} ifelse} {7 div} ifelse }",
                                    "{ dup 2 mul cvi 2 mod 1 add copy dup 2 mul cvi 2 mod 0 ne {mul} if }",
                                    "{ 1 index 2 mul cvi 2 mod 1 add copy dup 2 mul cvi 2 mod 0 ne {mul} if }",
                                    // The divisor is unchanged but the guards differ.
                                    "{ dup .25 ge {dup 1 add cvi 1 exch idiv} {0} ifelse cvi 2 mod 1 add copy "
                                    "dup .5 ge {dup 1 add cvi 1 exch idiv} {0} ifelse cvi 2 mod 1 eq {mul} if }"};
    double x[] = {.25, .75, .75, .625}, y[] = {.125, .75, .375, .25}, out[4][3];
    for (size_t j = 0; j < sizeof program / sizeof *program; ++j) {
        Function *f = compile(program[j]);
        CHECK(f);
        Registers *bank = registers_new(f);
        CHECK(bank && evaluate(f, bank, x, y, 2, out));
        CHECK(out[0][2] == (j == 3 ? 1 : y[0]) && out[1][2] == (j == 3 ? 1 : x[1] * y[1]));
        CHECK(evaluate(f, bank, x, y, 4, out));
        CHECK(j == 3 || (out[2][2] == y[2] && out[3][2] == y[3]));
        registers_drop(bank);
        function_drop(f);
    }
    // Two results where there should be three, but not for the first point.
    Function *f = compile("{ 1 index .5 ge {pop} if dup }");
    Registers *bank = registers_new(f);
    CHECK(bank && evaluate(f, bank, x, y, 1, out) && out[0][2] == y[0] && !evaluate(f, bank, x, y, 4, out));
    registers_drop(bank);
    function_drop(f);
    return 0;
}

int main(void)
{
    CHECK(!check_paths());
    CHECK(!check_quadratic());
    CHECK(!check_chains());
    CHECK(!check_resume());
    CHECK(!check_function("{ 2 copy ge not { 2 copy sub } { 2 copy sub neg } ifelse }", 0));
    CHECK(!check_function("{ cvi exch cvi exch 2 copy xor 127 and 1 index 1234 mul 701 mod 4 2 roll add 256 mod }", 1));
    CHECK(!check_function("{ 2 copy mul abs 3 1 roll cos exch sin exch 3 -1 roll }", 2));
    CHECK(!check_function("{ dup 90000 gt { 1 sub } if 1 }", 3));
    CHECK(!check_function("{ cvi -4 bitshift exch cvi 3 bitshift exch dup 1 add ln }", 4));
    CHECK(!check_function(
        "{ 2 copy floor cvi 1 add exch cvi exch mod 3 1 roll 1 add cvi 7 idiv exch 2 exp exch 3 -1 roll }", 5));
    CHECK(!check_function("{pop pop -1 0 atan 3 not true true and false or false xor {1} {0} ifelse}", 6));
    CHECK(!check_function("{pop pop 1 32 bitshift 1 -32 bitshift 2 30 bitshift}", 7));
    CHECK(!check_function("{pop pop -15 4 mod 2 3 exp 1 2 1 add bitshift}", 8));
    CHECK(!check_function("{pop cvi dup 0 eq {pop 0 0 7} "
                          "{dup 35000 exch idiv exch 62719 exch mod "
                          "true {1} {3 0 idiv} ifelse} ifelse}",
                          9));
    CHECK(!check_function("{cvi exch cvi dup mul add dup 65521 mod exch dup 701 idiv}", 10));
    CHECK(!check_function("{cvi 65521 mod exch cvi 65521 mod dup mul add dup 65521 mod exch dup 701 idiv}", 11));
    CHECK(!check_function("{cvi exch cvi exch 2 copy exch 3 bitshift 524287 and xor "
                          "2 index 509 mod 2 index 503 mod add 509 mod 4 2 roll "
                          "exch 53 mul add 9973 mod}",
                          12));
    CHECK(!check_function("{2 copy .5 mul exch .25 mul sub .125 add "
                          "2 index abs 50000 lt {2.5 add} if}",
                          13));
    CHECK(!check_function("{.001 add ln exch .03 mul .0007 add ln 2 copy add}", 14));
    CHECK(!check_function("{2 copy mul 1 index cvi 4 mod 3 index cvi 123456 sub roll}", 15));
    CHECK(!check_function("{2 copy mul 1 index cvi 4 mod -7 roll}", 16));
    CHECK(!check_function("{cvi 509 mod exch cvi 509 mod dup mul add dup 73 add 509 mod dup}", 17));
    CHECK(!check_function("{cvi 509 mod 73 add exch cvi 509 mod dup mul 2 copy add 509 mod}", 18));
    CHECK(!check_function("{1 index 9007199254740992 add 9007199254740992 sub "
                          "2 index sub .25 gt {1} {0} ifelse}",
                          19));
    CHECK(!check_function("{2 copy 2 copy add 3 1 roll sub add 2 index 2 mul sub "
                          "1 gt {1 0 idiv} {29} ifelse}",
                          20));
    CHECK(!check_function("{cvi 65535 mod exch cvi 65535 mod 65500 mul 97 add "
                          "65521 mod 1 index add 65521 mod 1 index}",
                          21));
    CHECK(!check_function("{cvi 65535 mod exch cvi 65535 mod 1200 mul 97 add "
                          "65521 mod 1 index add 65521 mod 1 index}",
                          22));
    CHECK(!check_function("{cvi 65535 mod exch cvi 65535 mod exch 2 copy exch "
                          "7 bitshift exch 12345 and -9 bitshift or 65535 and}",
                          23));
    CHECK(!check_function("{cvi 65535 mod exch cvi 65535 mod exch 2 copy exch "
                          "-8 bitshift exch 255 and 8 bitshift xor 13 add 65535 and}",
                          24));
    CHECK(!check_function("{cvi 65535 mod exch cvi 65535 mod exch dup dup 7 bitshift "
                          "65535 and xor dup -11 bitshift xor 77 add 65535 and}",
                          25));
    CHECK(!check_function("{cvi 65535 mod exch cvi 65535 mod exch dup dup -6 bitshift "
                          "xor dup 3 bitshift xor}",
                          26));
    CHECK(!check_function("{2 copy mul 500000 div cvi 2 mod index}", 27));
    CHECK(!check_function("{1 index 100000 sub dup mul sqrt ceiling cvi 2 mod index}", 28));
    // Two state coordinates, an odd tail and several intermediate
    // products with overlapping lifetimes in each half of the loop.
    static const char phase[] = "1 index .25 mul 1 index .75 mul add 3 1 roll "
                                "1 index .625 mul exch .375 mul sub abs exch pop dup 1 gt {.5 mul 1 add} if ";
    char body[83 * sizeof phase + 32] = "{ ";
    for (int j = 0; j < 83; ++j) strcat(body, phase);
    strcat(body, "2 copy sub }");
    CHECK(!check_function(body, 29));
    // More sequential forks than the nesting limit. Each copy must
    // preserve its own count until a later test restores the height.
    char copies[2048] = "{ ";
    for (int j = 0; j < 18; ++j) {
        size_t used = strlen(copies);
        int k = snprintf(copies + used, sizeof copies - used,
                         "dup %d mul cvi 2 mod 1 add copy dup %d mul cvi 2 mod 1 add "
                         "2 eq {add .5 mul} if exch pop exch ",
                         7 + 2 * j, 7 + 2 * j);
        CHECK(k > 0 && (size_t)k < sizeof copies - used);
    }
    CHECK(strlen(copies) + sizeof "2 copy sub abs }" <= sizeof copies);
    strcat(copies, "2 copy sub abs }");
    CHECK(!check_function(copies, 30));
    CHECK(!check_function("{2 copy 2 copy mul mul sub}", 31));
    CHECK(!check_function("{2 copy 2 copy sub mul mul}", 32));
    CHECK(!check_function("{2 copy dup .125 mul sub .03125 mul sub}", 33));
    CHECK(!check_function("{2 copy neg mul abs .125 add}", 34));
    // The first product is observed twice after the second one.
    CHECK(!check_function("{2 copy mul dup dup 4 -1 roll mul sub}", 35));
    // A checked quotient or remainder can feed a later stack width.
    // The branch skips a zero divisor. A signed quotient must remain signed.
    CHECK(!check_function("{dup 7 mul cvi 3 mod dup 0 ne {1 exch idiv mul} {pop} ifelse "
                          "dup cvi 2 mod 1 add copy dup cvi 2 mod 1 eq {add .5 mul} if "
                          "exch pop 2 copy sub abs}",
                          36));
    CHECK(!check_function("{dup 7 mul cvi 3 mod dup 0 ne {3 exch mod mul} {pop} ifelse "
                          "dup cvi 2 mod 1 add copy dup cvi 2 mod 1 eq {add .5 mul} if "
                          "exch pop 2 copy sub abs}",
                          37));
    CHECK(!check_function("{dup 7 mul cvi 3 mod 1 sub dup 0 ne {1 exch idiv mul} {pop} ifelse "
                          "dup cvi 2 mod 0 ne {1 index add .5 mul} if 2 copy sub abs}",
                          38));
    // A checked expression can be repeated after specializing a copy.
    // The second guard adds the active width to the same divisor test.
    CHECK(!check_function("{dup cvi 11 mod 5 sub dup 0 ne {23 exch idiv} {pop 0} ifelse "
                          "abs cvi 2 mod 1 add copy "
                          "dup cvi 11 mod 5 sub dup 0 ne {23 exch idiv} {pop 0} ifelse "
                          "abs cvi 2 mod 1 eq {add .5 mul} if exch pop 2 copy sub abs}",
                          39));
    CHECK(!check_function("{dup cvi 11 mod 5 sub dup 0 ne {23 exch mod} {pop 0} ifelse "
                          "abs cvi 2 mod 1 add copy "
                          "dup cvi 11 mod 5 sub dup 0 ne {23 exch mod} {pop 0} ifelse "
                          "abs cvi 2 mod 1 eq {add .5 mul} if exch pop 2 copy sub abs}",
                          40));
    // Dividing by zero gives zero, and what follows the program is not read.
    CHECK(!check_function("{0 1 index mul mod exch 0 mul cvi 4 exch idiv 7 0 div} 1 pop", 41));
    CHECK(!compile("{pop pop pop}"));
    CHECK(!compile("{3 -5 roll 0}"));
    CHECK(!mem_used());
    puts("Calculator function checks passed");
    return 0;
}
