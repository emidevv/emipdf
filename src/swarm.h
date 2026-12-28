// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "batch.h"
#include "color.h"
#include "press.h"
#include "roll.h"

// Very many small marks, painted in the order in which they come while nothing is kept of them
// but the picture. Threads read the text into rolls, place the marks of a roll in the tiles of the
// page, and paint the tiles, each from its last mark to its first: what lies under others is
// not painted at all.
typedef struct Swarm Swarm;

// What marks take from the graphics state.
typedef struct {
    Matrix m;          // to pixels
    Box clip;          // in whole pixels
    const Clip *seen;  // NULL if that is all, or the clips among which others are than upright boxes
    Pen pen;
    Color color[2];  // of fills and of lines
    double alpha[2];
    int space[2];          // IN_GRAY, IN_RGB, IN_CMYK, or 0
    ColorModel *model[2];  // for any other space, or NULL where numbers do not tell the colour
    unsigned odd[2];  // whether there is more to them
} Look;
// A pattern goes with the next colour, a blend mode and a mask with a dictionary. A clip that nobody
// can tell stays as long as the state.
enum { WITH_PATTERN = 1, WITH_BLENDING = 2, WITH_MASK = 4, WITH_CLIP = 8 };
// What a name sets in it: a dictionary, or a space, with which the colour begins anew.
enum {
    SETS_ALPHA = 1,
    SETS_LINE_ALPHA = 2,
    SETS_WIDTH = 4,
    SETS_CAP = 8,
    SETS_JOIN = 16,
    SETS_MITER = 32,
    SETS_DASH = 64,
    SETS_SPACE = 128,
    SETS_LINE_SPACE = 256,
    SETS_BLENDING = 512,
    SETS_MASK = 1024,
    SETS_FONT = 2048
};
typedef struct {
    unsigned sets;
    Look to;
    const struct Symbol *form;  // that the name draws
} Patch;
// A small form, which is read once and placed with the marks around it wherever it is drawn
typedef struct Symbol {
    const Word *w;
    size_t n;
    const Patch *const *patch;  // for each of its names
    Matrix m;
    Box box;
    bool group, knockout;
    int marks;  // also of the forms in it
} Symbol;

// Rolls that follow each other are placed together.
typedef struct {
    const Roll *roll;
    const Look *look;    // the states it takes back, the last saved first, and before them the one it begins with
    const Patch *const *patch;  // for each of its names
    Trail lead;                 // the path within which it begins
    unsigned tail;              // how the path is painted in which it ends, and the seed for that
    uint32_t seed;
    bool apart;                 // its lines are, as in fine_lines()
} Stretch;
typedef enum { ALL_PLACED, TOO_MUCH, STRANGE, NO_MEMORY } Placing;
typedef struct Sorted Sorted;
typedef struct {
    const Stretch *v;
    int n;
    bool knockout;  // only what is opaque goes over what is there in such a group
    int most;       // numbers that may be placed, and
    size_t cells;   // so many were
    // Those of the figures that were tried, also of a mark that did not get its room: in all of their tiles, and
    // if each lay in one
    size_t tried, once;
    // So far it went: the roll, and where in the text the first mark begins that is not placed.
    Placing how;
    int roll;
    uint32_t at;
    Sorted *sorted;  // before, memory for it or NULL
} Placement;

Swarm *swarm_new(int w, int h, Matrix page, int threads, Press *press);
void swarm_drop(Swarm *s);
// Any thread may place, each with a slot of its own.
void swarm_place(Swarm *s, Placement *p, int slot);
void sorted_drop(Sorted *p);
Sorted *swarm_spare(Swarm *s);
// These marks come after all others so far. The bytes that wait to be painted.
size_t swarm_add(Swarm *s, Sorted *p);
bool swarm_paint(Swarm *s, Pool *pool, Dust *dust);
