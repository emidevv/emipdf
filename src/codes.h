// SPDX-License-Identifier: AGPL-3.0-or-later
// Maps from codes to characters, and from those to Unicode: ISO 32000-1, 9.7.5
// and 9.10.3, and Adobe Technical Note 5014.
#pragma once
#include "file.h"

struct fz_context;
struct pdf_cmap;
typedef struct OwnMap OwnMap;
enum { MAPS = 5 };
// A map and those that it builds on. Those in the PDF standard come with the
// library, all others are streams.
typedef struct {
    struct pdf_cmap *part[MAPS];
    OwnMap *own[MAPS];        // for a map that we have read
    struct pdf_cmap *loaded;  // by the library, to be given back
} Map;

bool map_known(Map *map, const char *name);
// False if there is anything unusual in it. Then the library has to load it.
bool map_read(Map *map, File *file, Obj v);
bool map_load(Map *map, struct fz_context *ctx, File *file, Obj v);
void map_drop(Map *map, struct fz_context *ctx);
// Whether it can take a text apart, and in which direction it is written.
bool map_splits(const Map *map, bool *vertical);
// The next code of a text and its length, or 0. *matched is the byte length
// of the matched codespace range (1..4), or 0 if the bytes lie outside all ranges.
int map_code(const Map *map, Bytes text, unsigned *code, int *matched);
// -1 for a code without a character. len is 1..4 from map_code, or 0 if unknown.
int map_character(const Map *map, unsigned code, int len);
