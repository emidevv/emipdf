// SPDX-License-Identifier: AGPL-3.0-or-later
#include "installed.h"
#include "memory.h"
#include "program.h"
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
typedef struct Standard {
    struct Standard *next;
    char name[32];
    Bytes program;
} Standard;
struct Installed {
    Standard *base;
    Bytes gothic[GOTHIC_FACES], song;
    bool tried_song;
    bool tried[GOTHIC_FACES];
    bool scanned;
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

// Verify the PostScript name in the collection before opening the face.
static bool named_face(Bytes table, const char *wanted)
{
    size_t n = half(table, 2);
    size_t len = strlen(wanted);
    size_t strings = half(table, 4);
    if (table.len < 6 + 12 * n || strings < 6 + 12 * n) return false;
    for (size_t i = 0; i < n; i++) {
        size_t row = 6 + 12 * i;
        if (half(table, row + 6) != 6) continue;
        unsigned platform = half(table, row);
        if (platform != 1 && platform != 0 && platform != 3) continue;
        size_t step = platform == 1 ? 1 : 2;
        if (half(table, row + 8) != len * step) continue;
        Bytes name = piece(table, strings + half(table, row + 10), len * step);
        if (name.len != len * step) continue;
        size_t j = 0;
        for (; j < len; j++) {
            unsigned ch = step == 1 ? byte_at(name, j) : half(name, 2 * j);
            if (ch != (Byte)wanted[j]) break;
        }
        if (j == len) return true;
    }
    return false;
}

// A document can ask for SimSun by its Chinese name. Prefer a local
// copy. On macOS the first face in the Songti collection is a heavier
// Song design. Check its name before using it as a substitute.
Bytes installed_song(Installed **all)
{
    Bytes exact = installed_font(all, "SimSun");
    if (exact.len || !*all) return exact;
    if (!(*all)->tried_song) {
        (*all)->tried_song = true;
#ifdef __APPLE__
        Bytes b = map_font("/System/Library/Fonts/Supplemental/Songti.ttc");
        if (b.len) {
            Bytes names = sfnt_subtable(b, 0, "name");
            if (named_face(names, "STSongti-SC-Regular") || named_face(names, "STSongti-SC-Black"))
                (*all)->song = b;
            else munmap((void *)b.data, b.len);
        }
#endif
    }
    return (*all)->song;
}

// Use only the Japanese face of the system collection. It must be
// the first one, which is the one the outline reader will open.
Bytes installed_gothic(Installed **all, Gothic style)
{
#ifdef __APPLE__
    static const char *const names[] = {"HiraginoSans-W3", "HiraginoSans-W5", "HiraginoSans-W6"};
    static const char *const files[] = {"/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
                                        "/System/Library/Fonts/ヒラギノ角ゴシック W5.ttc",
                                        "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc"};
#else
    static const char *const names[] = {"NotoSansCJKjp-Regular", "NotoSansCJKjp-Medium", "NotoSansCJKjp-Bold"};
    static const char *const files[] = {"/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                                        "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
                                        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"};
#endif
    if ((unsigned)style >= GOTHIC_FACES) return (Bytes){0};
    if (!*all && !(*all = mem_zero(1, sizeof **all))) return (Bytes){0};
    if (!(*all)->tried[style]) {
        Bytes b = map_font(files[style]);
        (*all)->tried[style] = true;
        if (b.len) {
            if (named_face(sfnt_subtable(b, 0, "name"), names[style])) (*all)->gothic[style] = b;
            else munmap((void *)b.data, b.len);
        }
    }
    if (style != GOTHIC_REGULAR && !(*all)->gothic[style].len) return installed_gothic(all, GOTHIC_REGULAR);
    return (*all)->gothic[style];
}


#ifdef __APPLE__
Bytes standard_program(Installed **all, const char *name)
{
    const char *file = NULL;
    if (!strncmp(name, "Times-", 6)) file = "/System/Library/Fonts/Times.ttc";
    if (!file || strlen(name) >= 32) return (Bytes){0};
    if (!*all) {
        // Use the existing cache. Standard faces do not need the directory scan.
        if (!(*all = mem_zero(1, sizeof **all))) return (Bytes){0};
    }
    for (Standard *f = (*all)->base; f; f = f->next)
        if (!strcmp(f->name, name)) return f->program;
    Standard *f = take(&(*all)->arena, 1, sizeof *f);
    if (!f) return (Bytes){0};
    *f = (Standard){.next = (*all)->base};
    strcpy(f->name, name);
    (*all)->base = f;
    Bytes b = map_font(file);
    if (!b.len) return (Bytes){0};
    size_t count = full(b, 8);
    if (full(b, 0) == 0x74746366 && count && count <= 32 && 12 + 4 * count <= b.len && b.len <= (4u << 20)) {
        for (size_t i = 0; i < count; i++) {
            if (!named_face(sfnt_subtable(b, (int)i, "name"), name)) continue;
            // A cache entry owns the view. Collection offsets are relative
            // to the start of the file, so only its first index must change.
            Byte *view = take(&(*all)->arena, b.len, 1);
            if (view) {
                memcpy(view, b.data, b.len);
                memcpy(view + 12, b.data + 12 + 4 * i, 4);
                f->program = (Bytes){view, b.len};
            }
            break;
        }
    }
    munmap((void *)b.data, b.len);
    return f->program;
}
#else
Bytes standard_program(Installed **all, const char *name)
{
    (void)all;
    (void)name;
    return (Bytes){0};
}
#endif

Bytes installed_font(Installed **all, const char *name)
{
    static const char *const folders[] = {EMIPDF_FONTS};
    Name wanted;
    if (strlen(name) > 7 && name[6] == '+') name += 7;  // a part of the font
    if (!read_name(name, strlen(name), &wanted)) return (Bytes){0};
    if (!*all && !(*all = mem_zero(1, sizeof **all))) return (Bytes){0};
    if (!(*all)->scanned) {
        (*all)->scanned = true;
        for (size_t i = 0; i < sizeof folders / sizeof *folders; ++i) read_folder(*all, folders[i], 0);
    }
    Font *found = NULL, *regular = NULL;
    bool styled = false;
    for (Font *f = (*all)->fonts; f; f = f->next) {
        if (strcmp(f->name.family, wanted.family)) continue;
        if (f->name.bold || f->name.italic) styled = true;
        else if (!regular || strcmp(f->path, regular->path) < 0) regular = f;
        if (f->name.bold == wanted.bold && f->name.italic == wanted.italic &&
            (!found || strcmp(f->path, found->path) < 0))
            found = f;
    }
    // A comma can name a style synthesized by the application.
    // If a family has just one style, keep its shapes and metrics.
    if (!found && !styled && (wanted.bold || wanted.italic) && strchr(name, ',')) found = regular;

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
    for (int i = 0; i < GOTHIC_FACES; ++i)
        if (all->gothic[i].len) munmap((void *)all->gothic[i].data, all->gothic[i].len);
    if (all->song.len) munmap((void *)all->song.data, all->song.len);
    reset(&all->arena);
    mem_free(all);
}
