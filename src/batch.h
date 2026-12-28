// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "paint.h"
#include <stdatomic.h>

// One reader belongs to the interpreter. Each concurrent piece takes
// another reader. The last one hands the memory back to the stream.
// A piece that finds more than its batch interrupts the whole text, and
// the page is read once more in one piece.
typedef struct {
    Buffer bytes;
    struct FlateFlow *flow;
    _Atomic int readers;
    _Atomic bool *interrupted;
} Chunk;
void chunk_release(Chunk *chunk);

// A batch borrows PDF program bytes until staging completes. The probe only
// suggests boundaries. Drawing must parse and validate all records.
typedef enum { OUTLINES, POLYGONS, LABELS } BatchKind;
typedef struct Batch {
    struct Batch *next;
    struct Stage *stage;
    BatchKind kind;
    bool open;
    Bytes code;
    Color final_color;
    Obj resources, font;  // of the text around it, and the name of its font or picture
    Face *face;
    Matrix text;
    double final_size;
    double char_space, word_space, hscale, rise;
} Batch;
bool batch_probe(Batch *batch, Lexer *s, Matrix m, Pen pen, bool rgb, bool final, bool continuing, bool exhaustive);
// Resolve and stage each piece while later input is being decoded. All
// jobs must finish before compositing or dropping the scene. When a
// synchronous stage shortens code, continue at the unconsumed operator
// using its corrected final_size or final_color.
bool batch_stage(Scene *s, Batch *batch, Matrix m, Pen pen, Chunk *chunk);
bool batch_wait(Scene *s);
void batch_drop(Scene *s);
bool batch_paint(Pool *pool, Frame *im, const Placed *op);
// Adopt a completed opaque page on success, valid at this placement only.
bool batch_bitmap(Scene *s, Batch *batch, Frame image);
// Append one opaque glyph to a page-space color layer. On failure
// the interpreter discards that attempt and retries with ordinary paths.
bool batch_letter(Scene *s, Batch *run, Path path, Matrix device, Color color);

// Tiny marks, opaque or not, are painted as they are read, into a layer for the
// page which takes the same memory for any number of them.
typedef struct Dust Dust;
Dust *dust_new(int w, int h);
void dust_drop(Dust *d);
bool dust_tiny(Path path, Matrix m);
bool dust_dense(Path path, Matrix m);  // marks of a path that are too small and too close to each other for this
// Paint one path. 0 if its marks are not tiny, or if one may undo another,
// and -1 after a failure. The parts of a long path share way, first 0.
int dust_fill(Dust *d, Path path, Matrix m, Box clip, Color color, double opacity, bool even, int *way);
// One more rectangle x y w h of a path whose first parts went the given way
// round. False if it has to go into a path.
bool dust_rect(Dust *d, const double v[4], Matrix m, Box clip, int way);
// The same for the stroke of a thin line with many short pieces. The first
// tells how many marks it is, 0 if it is something else.
int dust_ribbon(Path path, Matrix m, const Pen *pen);
int dust_stroke(Dust *d, Path path, Matrix m, Box clip, const Pen *pen, Color color);
// Marks that others have already put together, for one tile of 16x16 pixels: their colour from 0
// to 255 times the area that they take, this area, and in which of 8x8 parts of the pixel it is.
// Any thread may bring a tile.
void dust_lay(Dust *d, int tile, const float (*ink)[4], const uint64_t *cells);
bool dust_settle(Dust *d, Pool *pool, Frame *im);
