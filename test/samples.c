// SPDX-License-Identifier: AGPL-3.0-or-later
#include "samples.h"
#include <stdio.h>
#include <string.h>

#define CHECK(x)                                                    \
    do {                                                            \
        if (!(x)) {                                                 \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); \
            return 1;                                               \
        }                                                           \
    } while (0)
#define STRING(x) (Bytes){(const Byte *)(x), sizeof(x) - 1}

static Samples *read_inline(Arena *a, Bytes code)
{
    Lexer l = lexer(code);
    Samples *s = inline_samples(NULL, a, &l);
    return s && word(token(&l), "Q") ? s : NULL;
}

int main(void)
{
    Arena arena = {0};
    Samples *s = read_inline(&arena, STRING("/W 3 /H 2 /CS /G /BPC 2 ID\r\n\x1b\xe4 EI Q"));
    CHECK(s && s->w == 3 && s->h == 2 && s->n == 1 && s->bits == 2 && s->stride == 1 && !s->stencil && !s->keyed);
    CHECK(s->raw.len == 2 && !memcmp(s->raw.data, "\x1b\xe4", 2) && s->decode[0] == 0 && s->decode[1] == 1);
    s = read_inline(&arena, STRING("/Width 2 /Height 1 /IM true /Decode [1 0] ID \x80 EI Q"));
    CHECK(s && s->stencil && s->raw.len == 1 && s->decode[0] == 1 && s->decode[1] == 0);
    s = read_inline(&arena, STRING("/W 2 /H 1 /BPC 8 /CS /RGB ID \377\0\0\0\0\377 EI Q"));
    CHECK(s && s->n == 3 && s->stride == 6 && !memcmp(s->raw.data, "\377\0\0\0\0\377", 6));
    s = read_inline(&arena, STRING("/W 4 /H 1 /BPC 8 /CS /G ID  EI  EI Q"));
    CHECK(s && !memcmp(s->raw.data, " EI ", 4));
    CHECK(!read_inline(&arena, STRING("/W 3 /H 2 /BPC 8 /CS /G ID 1 EI Q")));
    CHECK(!read_inline(&arena, STRING("/W 1 /H 1 /BPC 8 /CS /G ID a EIx Q")));
    CHECK(!read_inline(&arena, STRING("/W 1 /H 1 /BPC 8 /CS /G /F /Fl ID a EI Q")));
    CHECK(!read_inline(&arena, STRING("/W 1 /H 1 /BPC 3 /CS /G ID a EI Q")));
    reset(&arena);
    CHECK(!mem_used());
    puts("Inline picture checks passed");
    return 0;
}
