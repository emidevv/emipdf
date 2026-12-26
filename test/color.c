// SPDX-License-Identifier: AGPL-3.0-or-later
#include "color.h"
#include <stdio.h>
#include <string.h>

#define CHECK(x)                                                    \
    do {                                                            \
        if (!(x)) {                                                 \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); \
            return 1;                                               \
        }                                                           \
    } while (0)
static Obj spec(const char *text)
{
    Lexer l = lexer((Bytes){(const Byte *)text, strlen(text)});
    return object(&l);
}

int main(void)
{
    Scene page = {0};
    Color c;
    Obj pal = spec("[/Indexed /DeviceRGB 2 <ff0000 00ff00 0000ff>]");
    ColorModel *m = color_model(&page, pal);
    CHECK(m && color_model(&page, pal) == m);
    CHECK(color_convert(m, NULL, 0, &c) && c.r == 1 && !c.g && !c.b);
    Obj args[3] = {spec("1.2"), spec("0"), spec("0")};
    CHECK(color_convert(m, args, 1, &c) && !c.r && c.g == 1 && !c.b);
    CHECK(!color_convert(m, args, 2, &c));
    args[0] = spec("100");
    CHECK(color_convert(m, args, 1, &c) && !c.r && !c.g && c.b == 1);
    args[0] = spec(".5");
    m = color_model(&page, spec("[/Separation /Blue /DeviceRGB <</FunctionType 2 /Domain [0 1]"
                                " /C0 [1 1 1] /C1 [0 0 1] /N 2>>]"));
    CHECK(m && color_convert(m, NULL, 0, &c) && !c.r && !c.g && c.b == 1);
    CHECK(color_convert(m, args, 1, &c) && c.r == .75 && c.g == .75 && c.b == 1);
    CHECK(!color_model(&page, spec("[/Indexed /DeviceGray 2 <00ff>]")));
    CHECK(!color_model(&page, spec("[/Lab <</WhitePoint [0 1 0]>>]")));
    CHECK(!color_model(&page, spec("[/Separation /None /DeviceRGB null]")));
    m = color_model(&page, spec("[/Lab <</WhitePoint [.96422 1 .82521]>>]"));
    for (int l = 0; l <= 100; ++l) {
        args[0].num = l;
        CHECK(color_convert(m, args, 3, &c));
        CHECK(fabs(c.r - c.g) < 1e-5 && fabs(c.g - c.b) < 1e-5);
        if (!l) CHECK(c.r == 0);
        if (l == 50) CHECK(fabs(c.r - .46633) < .0001);
        if (l == 100) CHECK(c.r > .99999);
    }
    m = color_model(&page, spec("[/Lab <</WhitePoint [.95047 1 1.08883]>>]"));
    args[0].num = 53.241;
    args[1].num = 80.092;
    args[2].num = 67.203;
    CHECK(color_convert(m, args, 3, &c) && c.r > .999 && c.g < .001 && c.b < .001);
    color_drop(page.colors);
    reset(&page.arena);
    CHECK(!mem_used());
    puts("Tint transforms, indexed tables and CIE Lab checks passed");
    return 0;
}
