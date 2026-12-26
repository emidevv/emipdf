// SPDX-License-Identifier: AGPL-3.0-or-later
#include "decimal.h"
#include <stdio.h>
#include <string.h>

// The optimized parser must consume exactly the same bytes and produce
// exactly the same doubles as two scalar reads, even around a damaged token.
static bool same(const Byte *p, size_t n)
{
    Lexer a = {p, p + n}, b = a;
    double x = 0, y = 0, u = 0, v = 0;
    bool ok = quick_pair(&a, &x, &y);
    bool ref = quick_number(&b, &u) && quick_number(&b, &v);
    if (ok != ref || a.p != b.p || (ok && (x != u || y != v))) {
        fprintf(stderr, "decimal mismatch at size %zu, positions %td %td\n", n, a.p - p, b.p - p);
        return false;
    }
    return true;
}

static unsigned rng = 43;
static unsigned sample(void)
{
    rng = 1664525 * rng + 1013904223;
    return rng;
}

static bool seams(void)
{
    static const Byte input[] = " \t% 10 5 m h\r% f ET \nS";
    for (size_t j = 0; j < sizeof input; ++j) {
        Lexer s = {input, input + j};
        bool valid = spaces(&s);
        if (valid != (j <= 2 || input[j - 1] == '\r' || input[j - 1] == '\n' || input[j - 1] == 'S')) return false;
        if (s.p != s.end && *s.p != 'S') return false;
    }
    return true;
}

int main(void)
{
    if (!seams()) return 1;
    Byte p[90];
    const char spaces[] = {0, 9, 10, 12, 13, 32};
    int count = 0;
    for (int i = 0; i < 50000; ++i) {
        size_t pos = 0;
        if (sample() & 2) p[pos++] = i & 1 ? ' ' : '\n';
        for (int j = 0; j < 2; ++j) {
            unsigned whole = (sample() >> 16) % 10, frac = (sample() >> 16) % 11;
            for (unsigned k = 0; k < whole; ++k) p[pos++] = '0' + sample() % 10;
            p[pos++] = '.';
            for (unsigned k = 0; k < frac; ++k) p[pos++] = '0' + sample() % 10;
            p[pos++] = spaces[sample() % sizeof spaces];
        }
        for (size_t j = pos; j < sizeof p; ++j) p[j] = (Byte)(sample() >> 24);
        if (!same(p, sizeof p) || !same(p, (sample() >> 16) % 50)) return 1;
        p[(sample() >> 16) % pos] = (Byte)(sample() >> 16);
        if (!same(p, sizeof p)) return 1;
        count += 3;
    }
    printf("%d decimal checks passed\n", count);
    return 0;
}
