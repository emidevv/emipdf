// SPDX-License-Identifier: AGPL-3.0-or-later
// The table of a printer's profile against the library's colour engine, at every node, and damaged
// copies of the profile, which must not lead anybody out of it.
#include "../src/press.c"
#include "native_fitz.h"
#include <stdio.h>
#include <stdlib.h>

static uint32_t state = 1;
static uint32_t any(uint32_t n)
{
    state = state * 1664525u + 1013904223u;
    return (uint32_t)((uint64_t)state * n >> 32);
}

static int apart(uint64_t a, uint64_t b)
{
    int most = 0;
    for (int j = 0; j < 3; ++j) {
        int d = abs((int)(a >> 16 * j & 65535) - (int)(b >> 16 * j & 65535));
        if (d > most) most = d;
    }
    return most;
}

int main(void)
{
    fz_alloc_context alloc;
    fz_context *ctx = native_fitz(&alloc);
    if (!ctx) return 1;
    const fz_buffer *inks = fz_device_cmyk(ctx)->u.icc.buffer;
    Press p = {0};
    if (!printer(&p, (Bytes){inks->data, inks->len})) {
        fputs("the library's profile is refused\n", stderr);
        return 1;
    }
    int most = 0;
    for (int i = 0; i < PRESS_NODES; ++i) {
        int d = apart(press_work(&p, i), press_device[i]);
        if (d > most) most = d;
    }
    if (most > 160) {
        fprintf(stderr, "a colour is wrong by %d of 65535\n", most);
        return 1;
    }
    int read = 0;
    for (int i = 0; i < 3000; ++i) {
        size_t len = i % 4 ? inks->len : any((uint32_t)inks->len);
        Byte *copy = malloc(len + !len);
        if (!copy) return 1;
        memcpy(copy, inks->data, len);
        for (uint32_t k = any(6); len && k-- > 0;)
            copy[any(k % 2 ? len < 480 ? (uint32_t)len : 480 : (uint32_t)len)] = (Byte)any(256);
        Press q = {0};
        if (printer(&q, (Bytes){copy, len})) {
            ++read;
            for (int k = 0; k < 40; ++k) (void)press_work(&q, (int)any(PRESS_NODES));
        }
        (void)profile_need((Bytes){copy, len});
        free(copy);
    }
    printf("press: colours within %d of 65535, %d of 3000 damaged profiles read\n", most, read);
    fz_drop_context(ctx);
    return !read;
}
