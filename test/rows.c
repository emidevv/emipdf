// SPDX-License-Identifier: AGPL-3.0-or-later
// Undoes PNG's predictors of random rows, many at once, and compares them with the words of the standard.
#include "flate.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t state = 1;
static uint32_t any(uint32_t n)
{
    state = state * 1664525u + 1013904223u;
    return (uint32_t)((uint64_t)state * n >> 32);
}

static int distance(int a, int b) { return a < b ? b - a : a - b; }

// PNG, 9.2: a is to the left of the byte, b above it, and c above a.
static int predicted(int kind, int a, int b, int c)
{
    if (kind == 1) return a;
    if (kind == 2) return b;
    if (kind == 3) return (a + b) / 2;
    if (kind != 4) return 0;
    const int p = a + b - c, pa = distance(p, a), pb = distance(p, b), pc = distance(p, c);
    return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

int main(void)
{
    enum { TURNS = 40000 };
    for (int turn = 0; turn < TURNS; ++turn) {
        const size_t pixel = 1 + any(9), len = pixel + any(any(4) ? 60 : 700), count = any(24), step = len + 1;
        const size_t rest = any(2) ? any((uint32_t)step) : 0, size = count * step + rest, values = any(3) ? 256 : 5;
        const uint32_t only = any(9);
        Buffer rows = {0};
        Byte *want = calloc(count + 2, len), *to = want + len;  // behind a row of zeros
        if (!want || !reserve(&rows, size + 1, size + 1)) return 2;
        rows.len = size;
        for (size_t i = 0; i < size; ++i) rows.data[i] = (Byte)(i % step ? any((uint32_t)values) : only < 5 ? only : any(5));
        size_t all = 0;
        for (size_t i = 0; i < size; ++i) {
            const size_t at = i % step - 1;
            if (!(i % step)) continue;
            const int a = at >= pixel ? to[at - pixel] : 0, b = to[(ptrdiff_t)at - (ptrdiff_t)len];
            const int c = at >= pixel ? to[(ptrdiff_t)at - (ptrdiff_t)(len + pixel)] : 0;
            to[at] = (Byte)(rows.data[i] + predicted(rows.data[i - i % step], a, b, c));
            ++all;
            if (at + 1 == len) to += len;
        }
        if (!predict_all(&rows, len, (int)pixel) || rows.len != all || memcmp(rows.data, want + len, all)) {
            printf("turn %d: %zu rows of %zu bytes and %zu, %zu for a pixel\n", turn, count, len, rest, pixel);
            return 1;
        }
        free(want);
        discard(&rows);
    }
    Byte row[6] = {5};
    if (predict_rows(row, 6, 1, NULL, 5, 1) || predict_rows(row, 6, 1, NULL, 5, 6)) return 3;
    Buffer line = {0};
    if (!append(&line, "\1abc\r\n", 6, 6) || !predict_all(&line, 3, 3) || line.len != 3) return 3;
    discard(&line);
    printf("%d pictures of random rows right\n", TURNS);
    return 0;
}
