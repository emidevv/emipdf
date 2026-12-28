// SPDX-License-Identifier: AGPL-3.0-or-later
#include "installed.h"
#include "memory.h"
#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <strings.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// Where fonts lie. A test can name a folder of its own.
#ifndef EMIPDF_FONTS
#ifdef __APPLE__
#define EMIPDF_FONTS "/System/Library/Fonts", "/Library/Fonts"
#else
#define EMIPDF_FONTS "/usr/share/fonts", "/usr/local/share/fonts"
#endif
#endif
enum { MAX_ENTRIES = 16384, MAX_DEPTH = 4, MAX_PATH = 1024, LARGEST = 64 << 20 };

typedef struct {
    char family[64];
    bool bold, italic;
} Name;
typedef struct Font {
    struct Font *next;
    Name name;
    Bytes program;  // once it has been asked for
    bool mapped;
    char path[];
} Font;
struct Installed {
    Arena arena;
    Font *fonts;
    int entries;
};

// The length of this word if it stands here and is not the beginning of a longer one.
static size_t word_at(const char *s, size_t len, const char *word)
{
    const size_t n = strlen(word);
    return n <= len && !memcmp(s, word, n) && (n == len || s[n] < 'a' || s[n] > 'z') ? n : 0;
}

// A document and the file of a font seldom spell a name in the same way. These are one:
// TimesNewRomanPS-BoldMT, TimesNewRoman,Bold and Times New Roman Bold.
static bool read_name(const char *s, size_t len, Name *out)
{
    *out = (Name){0};
    size_t n = 0, k;
    for (size_t i = 0; i < len; i += k) {
        const char *at = s + i;
        const size_t left = n ? len - i : 0;
        const Byte c = (Byte)*at;
        if ((k = word_at(at, left, "Bold"))) out->bold = true;
        else if ((k = word_at(at, left, "Italic")) || (k = word_at(at, left, "Oblique"))) out->italic = true;
        else if ((k = word_at(at, left, "Regular")) || (k = word_at(at, left, "PS")) || (k = word_at(at, left, "MT")) ||
                 (k = word_at(at, left, "MS")))
            continue;
        else {
            k = 1;
            if (c >= 128 || n + 1 == sizeof out->family) return false;
            if (c >= 'A' && c <= 'Z') out->family[n++] = (char)(c + 'a' - 'A');
            if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) out->family[n++] = (char)c;
        }
    }
    return n > 0;
}

static void read_folder(Installed *all, const char *folder, int depth)
{
    DIR *dir = opendir(folder);
    for (struct dirent *e; dir && (e = readdir(dir)) && ++all->entries < MAX_ENTRIES;) {
        const char *dot = strrchr(e->d_name, '.');
        char path[MAX_PATH];
        const int size = snprintf(path, sizeof path, "%s/%s", folder, e->d_name) + 1;
        if (size < 1 || size > MAX_PATH) continue;
        Name name;
        if (!dot && depth < MAX_DEPTH) read_folder(all, path, depth + 1);
        if (!dot || strcasecmp(dot, ".ttf") || !read_name(e->d_name, (size_t)(dot - e->d_name), &name)) continue;
        Font *f = take(&all->arena, 1, sizeof *f + (size_t)size);
        if (!f) break;
        *f = (Font){.next = all->fonts, .name = name};
        memcpy(f->path, path, (size_t)size);
        all->fonts = f;
    }
    if (dir) closedir(dir);
}

static Bytes map_font(const char *path)
{
    struct stat st;
    void *p = MAP_FAILED;
    const int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return (Bytes){0};
    if (!fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size > 0 && st.st_size <= LARGEST)
        p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    return p == MAP_FAILED ? (Bytes){0} : (Bytes){p, (size_t)st.st_size};
}

Bytes installed_font(Installed **all, const char *name)
{
    static const char *const folders[] = {EMIPDF_FONTS};
    Name wanted;
    if (strlen(name) > 7 && name[6] == '+') name += 7;  // a part of the font
    if (!read_name(name, strlen(name), &wanted)) return (Bytes){0};
    if (!*all) {
        if (!(*all = mem_zero(1, sizeof **all))) return (Bytes){0};
        for (size_t i = 0; i < sizeof folders / sizeof *folders; ++i) read_folder(*all, folders[i], 0);
    }
    Font *found = NULL;
    for (Font *f = (*all)->fonts; f; f = f->next)
        if (!memcmp(&f->name, &wanted, sizeof wanted) && (!found || strcmp(f->path, found->path) < 0)) found = f;
    if (!found) return (Bytes){0};
    if (!found->mapped) found->program = map_font(found->path);
    found->mapped = true;
    return found->program;
}

void installed_drop(Installed *all)
{
    if (!all) return;
    for (Font *f = all->fonts; f; f = f->next)
        if (f->program.len) munmap((void *)f->program.data, f->program.len);
    reset(&all->arena);
    mem_free(all);
}
