// SPDX-License-Identifier: AGPL-3.0-or-later
// Run with the directory containing imagen.pbm and the embedded streams.
#include "jbig2.h"
#include "memory.h"
#include <dirent.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static double slowest;

static double seconds(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static Bytes load(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) return (Bytes){0};
    fseek(f, 0, SEEK_END);
    size_t n = ftell(f);
    rewind(f);
    Byte *p = malloc(n + 1);
    if (!p || fread(p, 1, n, f) != n) abort();
    p[n] = 0;
    fclose(f);
    return (Bytes){p, n};
}

static unsigned next_random(void)
{
    static unsigned k = 0x5337cc1u;
    k ^= k << 13;
    k ^= k >> 17;
    k ^= k << 5;
    return k;
}

// Deterministically mutate both segment headers and coded data. Pass an
// exact-size allocation to the decoder so ASan can see short tail reads.
static void mutate(Bytes data, Bytes globals, int w, int h, Byte *out)
{
    bool global = globals.len && (next_random() & 1);
    Bytes *b = global ? &globals : &data;
    size_t n = b->len;
    if (!n) return;
    unsigned op = next_random() % 8;
    size_t at = next_random() % n;
    if (op == 0) n = at;
    Byte *p = malloc(n ? n : 1);
    if (!p) abort();
    memcpy(p, b->data, n);
    if (op == 1) {
        size_t span = 1 + next_random() % (n - at);
        memset(p + at, next_random() & 1 ? 0 : 255, span);
    } else if (op == 2) {
        size_t span = 1 + next_random() % (n - at);
        memmove(p + at, p + next_random() % (n - span + 1), span);
    } else if (op) {
        int flips = op < 6 ? 1 : 2 + next_random() % 12;
        while (flips--) {
            p[at] ^= (Byte)(1u << (next_random() & 7));
            at = next_random() % n;
        }
    }
    *b = (Bytes){p, n};
    double t = seconds();
    jbig2_shared(data, globals, w, h, out, NULL, NULL);
    t = seconds() - t;
    if (t > slowest) slowest = t;
    if (mem_used()) abort();
    free(p);
}

int main(int argc, char **argv)
{
    if (argc < 2) return 2;
    int rounds = argc == 4 && !strcmp(argv[2], "--fuzz") ? atoi(argv[3]) : 0;
    DIR *dir = opendir(argv[1]);
    if (!dir) return 2;
    char path[2048];
    snprintf(path, sizeof path, "%s/imagen.pbm", argv[1]);
    Bytes pbm = load(path);
    int w, h, n;
    if (!pbm.data || sscanf((const char *)pbm.data, "P4 %d %d%n", &w, &h, &n) != 2) return 2;
    int stride = (w + 7) / 8;
    size_t size = (size_t)h * stride;
    if (pbm.len != n + 1 + size) return 2;
    Byte *out = malloc(size);
    struct dirent *e;
    int good = 0, total = 0;
    while ((e = readdir(dir))) {
        char *name = e->d_name;
        size_t len = strlen(name);
        if (len <= 4 || strcmp(name + len - 4, ".jb2") || strstr(name, ".globales.") ||
            (argc == 3 && !strstr(name, argv[2])))
            continue;
        snprintf(path, sizeof path, "%s/%s", argv[1], name);
        Bytes data = load(path);
        snprintf(path, sizeof path, "%s/%.*s.globales.jb2", argv[1], (int)len - 4, name);
        Bytes g = load(path);
        ++total;

        int errors = 0, first = -1;
        if (jbig2_shared(data, g, w, h, out, NULL, NULL)) {
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    int i = y * stride + x / 8;
                    if (!((pbm.data[n + 1 + i] ^ out[i]) & (128 >> (x % 8)))) {
                        if (first < 0) first = y * w + x;
                        ++errors;
                    }
                }
            if (!errors) ++good;
            else printf("%s %d wrong, first (%d,%d)\n", name, errors, first % w, first / w);
        } else printf("%s refused\n", name);
        if (mem_used()) abort();
        if (rounds) {
            for (int i = 0; i < rounds; ++i) mutate(data, g, w, h, out);
            fprintf(stderr, "%d mutations through %s, slowest %.3f s\n", rounds * total, name, slowest);
            slowest = 0;
        }
        free((void *)data.data);
        free((void *)g.data);
    }
    free(out);
    free((void *)pbm.data);
    closedir(dir);
    printf("%d/%d exact\n", good, total);
    return good != total || !total;
}
