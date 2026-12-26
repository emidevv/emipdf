// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "coverage.h"

// Font outlines come from program.c, or from MuPDF for the few programs and
// glyphs that it does not read, and are kept in em coordinates.
// In vertical writing the pen moves by down, and origin is the place in the
// glyph that has to lie on the pen. A Type 3 glyph that is more than one
// filled outline comes as its procedure, to be run by content.c. Bytes for
// which the map of the font has no character are absent: nothing is painted
// and the pen stays.
typedef struct {
    Path path;
    double advance, down;
    Point origin;
    Obj procedure;
    const Stamp *stamp;
    bool absent;
} Glyph;
Face *font_find(FontCache **cache, File *file, Obj key);
Face *font_default(FontCache **cache, File *file);
bool font_procedural(const Face *face);
bool font_vertical(const Face *face);
Obj font_resources(const Face *face);
Matrix font_space(const Face *face);  // from the space of a procedure to the em
bool font_glyph(Face *face, Bytes text, size_t *i, Glyph *glyph);
// The fonts that a program selects, the first at its beginning. They are opened side by side,
// and the letters that the program shows are outlined by all threads.
enum { MOST_SELECTED = 32 };
typedef struct {
    Bytes name;
    Obj dict;
} Selected;
void fonts_ahead(FontCache **cache, File *file, const Selected *font, int count, Bytes program);
bool font_known(const FontCache *cache, Obj key);
void font_drop(FontCache *cache);

// For the library: draw the next page without refinements of our own, and
// whether this page has met a pattern in blocks of cells.
extern bool plain_page, blocks_used;
