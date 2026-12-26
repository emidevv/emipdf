// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "file.h"
#include "path.h"

// A program is a list of immutable paints in submission order. Nested forms,
// patterns and soft masks point to their own programs in local coordinates.
// The owner frees the complete graph in one call after painting.
typedef struct Program Program;
typedef struct Draw Draw;
typedef struct Clip Clip;
typedef struct FontCache FontCache;
typedef struct FormCache FormCache;
typedef struct Face Face;

typedef struct {
    double r, g, b;
} Color;
typedef enum {
    NORMAL,
    MULTIPLY,
    SCREEN,
    DIFFERENCE,
    LUMINOSITY,
    HUE,
    SATURATION,
    COLOR,
    DARKEN,
    LIGHTEN,
    OVERLAY,
    HARD_LIGHT,
    SOFT_LIGHT,
    EXCLUSION,
    DODGE,
    BURN
} Blend;
typedef struct {
    int n;
    double phase, period, duty;
    double lengths[];
} Dash;
typedef struct {
    double width, miter;
    int cap, join;
    const Dash *dash;
} Pen;
typedef struct {
    Color color;
    double alpha;
    Blend mode;
    Program *pattern, *mask;
    const Obj *mask_options;  // NULL for a plain luminosity mask without /TR or /BC
    Matrix mask_ctm;
} Ink;
struct Clip {
    const Clip *parent;
    Path path;
    Matrix ctm;
    bool even;
    bool shown;  // text that has been painted, too, or a clip in such text
};
typedef enum { FILL, STROKE, FORM, SHADING, IMAGE, POINTS, BATCH, LETTERS } DrawKind;
struct Draw {
    Draw *next;
    DrawKind kind;
    bool even, pattern_glyph;  // a patterned glyph retained in its own coordinates
    bool letter, cell;         // a picture in a Type 3 glyph, one that is cut by the cell of a pattern
    bool vast;                 // a picture of so many samples that it is no strip of a larger one
    Matrix ctm;
    const Clip *clip;
    Ink ink;
    Path path;
    Pen pen;
    double stroke_alpha;  // stroke opacity inherited by a non-group form
    struct Batch *batch;
    struct PointRun *points;
    union {
        struct Letters *letters;    // LETTERS
        const struct Stamp *stamp;  // FILL retained for a clipped glyph
    };
    Program *child;
    Obj resource;
    const struct Samples *samples;
};
struct Program {
    Draw *first, *last;
    Obj object, resources, shading;
    Box box;
    Matrix matrix;
    bool isolated, group, knockout, pattern, complete, sets_state;
    bool inside;   // all marks lie within the box, which so clips nothing
    bool glyph;    // a Type 3 procedure, which starts with d0 or d1
    bool apart;    // has no LETTERS any more, nor have the programs in it
    bool rich;     // has pictures, shadings or soft masks, also in its forms and patterns
    bool blends;   // has marks with a blend mode, also in its forms
    bool lending;  // came out as it did because of the opacity of the form, or of its lack
    bool solid;    // a cell whose copies together are one area in the colour of its last mark
    double dx, dy;
    double thinnest;  // of its lines, in the units around it. 0 if there is none, or if that does not matter
    unsigned draws;   // that were read for it
};
enum { MAX_CALLS = 96 };  // forms in forms
typedef struct Scene Scene;
// What paints the marks of a page while the rest is still being read: 1 if they are
// painted, 0 if this page has to be known as a whole, -1 if it cannot be drawn.
typedef struct {
    int (*paint)(void *page, Scene *s);
    bool (*settle)(void *page, Scene *s);  // put the tiny marks so far on the picture
    void *page;
    bool whole;  // paint no part of an unfinished path
} Painter;
struct Scene {
    File *file;
    FontCache **fonts;
    FormCache **forms;
    Arena arena;
    Arena marks;  // the marks of the page itself, with their paths and clips
    Painter painter;
    size_t part, full;     // how much marks may take, and what they have when it is time to paint
    size_t batched, most;  // what their batches have, and the same for both together
    int parts;             // that have been painted
    Program page, notes;   // the contents of the page, and its annotations
    unsigned nodes, strays;
    unsigned rescaled;  // draws read again because their fine lines came at another scale
    size_t decoded;
    struct ColorModel *colors, **color_slots;
    struct Found *found;  // resources by their names
    struct Stage *stages;
    int width, height;
    struct Fragments *fragments;
    struct Memo **memo, *running;  // programs by what they ran with, and those still being read
    unsigned memo_size, memo_count;
    struct Layers *layers;
    int depth;
    const Program *open[MAX_CALLS + 1];  // the page, or its notes, and the forms that are being read
    bool contiguous, plain_paths, packed;
    bool cut;           // damaged data end earlier than they should
    bool miscut;        // the text was divided in a wrong place, or is damaged: read it as a whole
    bool oversized;     // a row of marks needs ordinary paths even in a single stream
    struct Dust *dust;  // tiny marks are painted at once
    bool dusty;         // and there are some that are not yet on the picture
    bool misled;        // a path was painted in parts that is no such fill, or something else went wrong
};
// Read a page. forms may point to a per-document cache: only plain leaf programs
// without page-local references survive a scene reset. A rejected speculative
// decode is tried again without chunk boundaries (contiguous) or without packed
// records (plain_paths), every time with a fresh page arena. Long pages are handed
// to the painter in parts. What it has painted is gone from s->page.
bool interpret(Scene *s, File *file, FontCache **fonts, const Page *page, FormCache **forms, bool contiguous,
               bool plain_paths, Painter painter);
void forms_drop(FormCache *forms);
void scene_free(Scene *s);
