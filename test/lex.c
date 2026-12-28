// SPDX-License-Identifier: AGPL-3.0-or-later
#include "lex.h"
#include <stdio.h>
#include <string.h>

// Whatever object() passes over at once, it has to stop where one token after the other ends.
static bool same_end(Bytes text)
{
    Lexer all = lexer(text), one = all;
    const Obj v = object(&all);
    int depth = 0;
    do {
        const Obj t = token(&one);
        if (t.kind <= INVALID) return v.kind <= INVALID;
        depth += (t.kind == ARRAY || t.kind == DICT) - (t.kind == RBRACKET || t.kind == RDICT);
    } while (depth);
    return v.kind == ARRAY && all.p == one.p;
}

static bool lists(void)
{
    static const Byte other[] = "R0 \t\n]-.a/(%<+";
    Byte text[200] = "[";
    size_t n = 1;
    for (int i = 0; n < 150; ++i) {
        const char *gap = i % 7 ? " " : "\r\n ";
        n += (size_t)snprintf((char *)text + n, sizeof text - n, "%d %d R%s", i * i * i, i % 11 / 10, gap);
    }
    text[n++] = ']';
    if (!same_end((Bytes){text, n})) return false;
    for (size_t i = 1; i < n; ++i)
        for (size_t j = 0; j < sizeof other - 1; ++j) {
            const Byte was = text[i];
            text[i] = other[j];
            const bool ok = same_end((Bytes){text, n}) && same_end((Bytes){text, i + 1});
            text[i] = was;
            if (!ok) return false;
        }
    return true;
}

// How viewers read what is not written as a number should be
static bool odd_numbers(void)
{
    static const struct {
        const char *text;
        Kind kind;
        double value;
    } cases[] = {
        {"-1.5", NUMBER, -1.5}, {"+.5", NUMBER, .5}, {"4.", NUMBER, 4}, {"--5", NUMBER, -5},
        {"---.5", NUMBER, -.5}, {"0.25-31", NUMBER, .25}, {"7-", NUMBER, 7}, {"-", NUMBER, 0}, {"+", NUMBER, 0},
        {".", NUMBER, 0}, {"-.", NUMBER, 0}, {"-1234567890.0625000000", NUMBER, -1234567890.0625},
        {"1e-05", KEYWORD, 0}, {"1.2.3", KEYWORD, 0}, {"+-5", KEYWORD, 0}, {"-+5", KEYWORD, 0},
        {"5+5", KEYWORD, 0}, {"8#101", KEYWORD, 0}, {"-|", KEYWORD, 0}, {"0x1F", KEYWORD, 0},
    };
    for (size_t i = 0; i < sizeof cases / sizeof *cases; ++i) {
        char text[80];
        const char *odd = cases[i].text;
        const int n = snprintf(text, sizeof text, "%s<</A %s/B 9>>", odd, odd);
        Lexer s = lexer((Bytes){(const Byte *)text, (size_t)n});
        const Obj v = token(&s), d = object(&s);
        if (v.kind != cases[i].kind || v.raw.len != strlen(odd) || v.num != cases[i].value) return false;
        if (d.kind != DICT || s.p != s.end) return false;
    }
    return true;
}

int main(void)
{
    if (!lists() || !odd_numbers()) return 1;
    puts("Lists of references end where their tokens do, and odd numbers do not end what is around them");
    return mem_used() != 0;
}
