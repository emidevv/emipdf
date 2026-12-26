// SPDX-License-Identifier: AGPL-3.0-or-later
#include "lex.h"
#include <stdio.h>
#include <string.h>

static bool check(const char *src, size_t n, const char *want)
{
    Buffer b = {0};
    for (size_t i = 0; i <= n; ++i) {
        Compact c = {.out = &b, .limit = 128};
        const Byte *data = (const Byte *)src;
        b.len = 0;
        if (!compact_code(&c, (Bytes){data, i}) || !compact_code(&c, (Bytes){data + i, n - i}) ||
            b.len != strlen(want) || (b.len && memcmp(b.data, want, b.len)))
            return false;
    }
    discard(&b);
    return true;
}

#define FOLD(x, y)                                 \
    do {                                           \
        if (!check(x, sizeof(x) - 1, y)) return 1; \
    } while (0)
int main(void)
{
    FOLD("", "");
    FOLD("   \t\f\0\0         \n\r  ", "");
    FOLD(" \0  1    \n\f0  \r 0  rg\n", "1 0 0 rg ");
    FOLD("  1      0   (test   )  Tj\r\n", "1 0 (test   )  Tj\r\n");
    FOLD("  1  \t%  one \r\n 2", "1 %  one \r\n 2");
    FOLD("  1\0  <11  77>  Tj", "1 <11  77>  Tj");
    FOLD("  q  BI /W  1\r ID   \t\n EI  Q", "q BI /W  1\r ID   \t\n EI  Q");
    Buffer b = {0};
    Compact c = {.out = &b, .limit = 3};
    if (compact_code(&c, (Bytes){(const Byte *)" 1  0 0 rg", 10})) return 1;
    discard(&b);
    puts("Whitespace and chunk boundary checks passed");
    return mem_used() != 0;
}
