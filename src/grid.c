// SPDX-License-Identifier: AGPL-3.0-or-later
// Runs while the renderer is built, and writes C. What the library makes of DeviceCMYK is the same
// for every file, and to set up its colour engine takes longer than most pages do.
#include "press.h"
#include "engine.h"
#include "native_fitz.h"
#include <stdio.h>

int main(void)
{
    fz_alloc_context alloc;
    fz_context *ctx = native_fitz(&alloc);
    if (!ctx) return 1;
    const fz_buffer *inks = fz_device_cmyk(ctx)->u.icc.buffer, *screen = fz_device_rgb(ctx)->u.icc.buffer;
    Engine e;
    if (!engine_open(&e, (Bytes){inks->data, inks->len}, (Bytes){screen->data, screen->len})) return 1;
    puts("#include \"press.h\"\nconst uint64_t press_device[PRESS_NODES] = {");
    for (int i = 0; i < PRESS_NODES; ++i)
        printf("0x%llx,%s", (unsigned long long)engine_node(&e, i), i % 8 == 7 ? "\n" : "");
    printf("};\nconst uint32_t press_screen_size = %zu;\nconst Byte press_screen[] = {\n", screen->len);
    for (size_t i = 0; i < screen->len; ++i) printf("%d,%s", screen->data[i], i % 32 == 31 ? "\n" : "");
    puts("};");
    return fflush(stdout) != 0 || ferror(stdout);
}
