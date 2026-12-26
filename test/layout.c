// SPDX-License-Identifier: AGPL-3.0-or-later
#include "layout.h"
#include <stdio.h>
#include <string.h>

#define CHECK(x)                                                    \
    do {                                                            \
        if (!(x)) {                                                 \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); \
            return 1;                                               \
        }                                                           \
    } while (0)

static int build(Byte *out, unsigned a, unsigned b)
{
    return snprintf((char *)out, 256,
                    "/DeviceRGB cs 0.%04u 0.%04u 0.650 scn %07u.2500 1 m %07u.25 1 4.00 %04u.00 "
                    "4.00 %04u.00 c 0 2 l %07u.2500000 1 l h f",
                    b, b, a, a, b, b, a);
}

int main(void)
{
    Layout l = {0};
    Byte raw[256], changed[256];
    Point p[CELL_EDGES] = {{12345.25, 1}, {4, 5678}, {0, 2}};
    int length = build(raw, 12345, 5678), n = -1;
    layout_fit(&l, (Bytes){raw, (size_t)length}, p, 3, true);
    CHECK(l.length == length && l.repeats == 3);
    Color c;
    for (unsigned i = 0; i < 20000; ++i) {
        unsigned a = i * 179381u % 10000000u, b = i * 7541u % 10000;
        CHECK(build(changed, a, b) == length);
        memset(changed + length, ' ', 16);
        Lexer s = {changed, changed + length + 16};
        CHECK(layout_next(&l, &s, p, &n, &c) && n == 3 && s.p == changed + length);
        CHECK(p[0].x == a + .25 && p[0].y == 1 && p[1].x == 4 && p[1].y == b && p[2].x == 0 && p[2].y == 2);
        CHECK(c.r == b / 10000. && c.g == c.r && c.b == .65);
    }
    // Damage every position in turn, including the operator delimiter.
    for (int i = 0; i <= length; ++i) {
        Byte save = changed[i];
        changed[i] = 255;
        Lexer s = {changed, changed + length + 16};
        CHECK(!layout_next(&l, &s, p, &n, &c) && s.p == changed);
        changed[i] = save;
    }
    // Changing just one end of the repeated cubic control invalidates
    // the binding even though it preserves all digit positions.
    changed[l.at[5]] = changed[l.at[5]] == '5' ? '6' : '5';
    Lexer s = {changed, changed + length + 16};
    CHECK(!layout_next(&l, &s, p, &n, &c) && s.p == changed);
    CHECK(build(changed, 12345, 5678) == length);
    Layout incomplete = l;
    for (int fields = 0; fields < 7; ++fields) {
        incomplete.fields = fields;
        CHECK(!layout_next(&incomplete, &s, p, &n, &c) && s.p == changed);
    }
    changed[l.at[0]] = '2';
    CHECK(!layout_next(&l, &s, p, &n, &c) && s.p == changed);
    for (int i = 0; i < length + 16; ++i) {
        Lexer short_record = {changed, changed + i};
        CHECK(!layout_next(&l, &short_record, p, &n, &c) && short_record.p == changed);
    }
    puts("20000 layout checks and mutation checks passed");
    return 0;
}
