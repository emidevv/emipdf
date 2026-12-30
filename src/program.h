// SPDX-License-Identifier: AGPL-3.0-or-later
// What a font program says about its characters, and their outlines.
#pragma once
#include "path.h"
#include "tokens.h"

// Reads beyond a damaged table give zero.
static inline unsigned byte_at(Bytes b, size_t i) { return i < b.len ? b.data[i] : 0; }
static inline unsigned half(Bytes b, size_t i) { return byte_at(b, i) << 8 | byte_at(b, i + 1); }
static inline uint32_t full(Bytes b, size_t i) { return (uint32_t)half(b, i) << 16 | half(b, i + 2); }
static inline Bytes piece(Bytes b, size_t at, size_t len)
{
    if (at >= b.len) return (Bytes){0};
    return (Bytes){b.data + at, len < b.len - at ? len : b.len - at};
}
Bytes sfnt_subtable(Bytes file, int which, const char *tag);
Bytes sfnt_table(Bytes file, const char *tag);
// Whether this font of a collection has the compact outlines of the first.
bool sfnt_alike(Bytes file, int which);

// The character maps of a TrueType font that PDF knows of: by Unicode, by the
// codes of a symbol font, and by those of the old Macintosh.
typedef struct {
    Bytes text;
    bool rising;
} Chart;
typedef struct {
    Chart unicode, symbol, roman;
    bool any;
} Charts;
Charts charts(Bytes file, int which);
// The glyph of a character, or -1 if the map does not have it. A segment can
// name glyph 0 on purpose. In a list of glyphs a 0 means that there is none.
int chart(const Chart *map, uint32_t character);

// Compact fonts, Adobe Technical Note 5176.
typedef struct {
    size_t count, size, offsets, data, end;
} Index;
typedef struct {
    size_t names, codes, glyphs;
    bool keyed;
} Cff;
bool cff_font(Bytes c, Cff *font);
// The string or character number of each glyph after the first, until "see"
// says no.
bool cff_names(Bytes c, const Cff *font, bool (*see)(void *, unsigned id, unsigned gid), void *arg);

// The outlines of a program, read without hints: at the size they are kept in,
// those would move a point by a thousandth of the em at most.
typedef struct Shapes Shapes;
// NULL if this is no program that we know everything about.
const Shapes *shapes_open(Arena *a, Bytes program);
int shapes_count(const Shapes *s);
// The first glyph with this name, or 0.
int shapes_named(const Shapes *s, const char *text);
// The names of the glyphs, in any order. False once "see" has said no.
bool shapes_names(const Shapes *s, bool (*see)(void *, Bytes name, unsigned gid), void *arg);
// Append the outline of a glyph, a character number in a font with keys. 0 if
// something about it is unusual: then the library has to say what it is.
// "wide" gets the advance in the program.
bool shapes_outline(const Shapes *s, int gid, Builder *out, double *wide);
