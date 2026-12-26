// SPDX-License-Identifier: AGPL-3.0-or-later
// Maps from codes to characters, and from those to Unicode: ISO 32000-1, 9.7.5
// and 9.10.3, and Adobe Technical Note 5014.
#pragma once
#include "file.h"

struct fz_context;
struct pdf_cmap;
enum { MAPS = 5, CODES = 65536 };
// A map and those that it builds on. Those in the PDF standard come with the
// library, all others are streams.
typedef struct {
    struct pdf_cmap *part[MAPS];
    uint32_t *table[MAPS];    // characters plus one, for a map that we have read
    struct pdf_cmap *loaded;  // by the library, to be given back
} Map;

bool map_known(Map *map, const char *name);
// False if there is anything unusual in it. Then the library has to load it.
bool map_read(Map *map, File *file, Obj v);
bool map_load(Map *map, struct fz_context *ctx, File *file, Obj v);
void map_drop(Map *map, struct fz_context *ctx);
// Whether it can take a text apart, and in which direction it is written.
bool map_splits(const Map *map, bool *vertical);
// The next code of a text and its length, or 0.
int map_code(const Map *map, Bytes text, unsigned *code);
// -1 for a code without a character.
int map_character(const Map *map, unsigned code);
