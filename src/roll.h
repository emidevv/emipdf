// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "geom.h"
#include "memory.h"

// A piece of a drawing, read without knowing the graphics state in which it begins, so
// that many threads can read one text. The records stand in the order of the text. A roll
// ends in front of the first operation that is none of them. It can begin and end within a path.
typedef enum {
    RING,     // a subpath or a part of it: n points, and if one is bent a bit for each where a curve begins
    RECT,     // x y w h
    PAINT,    // the path that ends here
    WINDOW,   // and becomes a clip
    SAVE,     // q
    RESTORE,  // Q
    TURN,     // cm
    SET,      // w, J, j or M, by its letter
    TINT,     // a colour of n numbers
    NAMED,    // gs, cs, CS or Do: the name number n
    DASHES    // n lengths, and the phase
} RollKind;
// Of a ring: it is closed, has curves, goes on from the last point of the one before, or in the next.
enum { SHUT = 1, BENT = 2, ONGOING = 4, BROKEN = 8 };
enum { FILLED = 1, EVENLY = 2, STROKED = 4 };                // of a path
enum { OF_LINES = 1, IN_GRAY = 2, IN_RGB = 4, IN_CMYK = 8 };  // of a colour, which can also keep the space
typedef union {
    double v;
    struct {
        uint8_t kind, flag;
        uint16_t n;
        uint32_t at;  // where the operation begins in the text
    };
    uint64_t bits;
} Word;

// What is left at the end of the operations which set the state: for each kind the last one.
enum { WIDTH, CAPS, JOINS, MITER, DASHING, FILL_SPACE, FILL_COLOR, LINE_SPACE, LINE_COLOR, SETTERS };
enum { ROLL_DEPTH = 128, ROLL_NAMES = 1024, ROLL_STATES = 4096, ROLL_CLIPS = 64, ROLL_BELOW = 256 };
typedef struct {
    uint32_t last[SETTERS];  // 1 more than its place, or 0
    int states, clips;       // where those of this level begin in the lists below
    Matrix turn;             // what cm has done in it
    bool turned;
} Level;
typedef struct {
    int ended, begun;  // levels of others that it ends, and its own that go on
} Nesting;
typedef struct {
    uint32_t at;
    int name;
} RollState;  // a gs, of which the last with its name counts in each level
typedef struct {
    uint32_t at, end;
    Matrix turn;  // what cm has done before in this level
} RollClip;
typedef struct {
    Bytes text;
    uint32_t at;  // where it comes first
    char op;      // g for gs, c for cs, C for CS, D for Do, O for a layer of marked content
} RollName;
typedef struct {
    Word *w;
    size_t n, cap;
    size_t from, to;             // the part of the text
    int marks;                   // subpaths, and parts of long ones
    bool lead;                   // it begins within a path: the first point is not known
    size_t tail;                 // the first word of the path in which it ends, or SIZE_MAX,
    uint32_t tail_at;            // and where this path begins
    int below, depth;           // so many saved states it takes back that it has not saved, and leaves
    uint32_t taken[ROLL_BELOW];  // where it takes them back
    Level level[ROLL_DEPTH];     // the state after those, and one more for each that it leaves
    int states, clips, names;
    RollState state[ROLL_STATES];
    RollClip clip[ROLL_CLIPS];
    RollName name[ROLL_NAMES];
    uint16_t index[2 * ROLL_NAMES];  // 1 more than the number of a name, by its letters
    Nesting marked, lenient;         // marked content, and BX
    bool full;                       // it ends only because one of its lists does
} Roll;

// How a path that is not finished at the end of a roll goes on.
typedef struct {
    unsigned how;         // what is done with it, or 0 if there is no such path
    uint32_t seed;        // the same for all its parts
    bool apart;           // as in fine_lines(), if its pen is that fine
    bool open;            // its last ring can go on,
    bool drawn;           // has a line, if only to where it began,
    bool moved;           // and has got away from there
    Point first, second;  // the first two points that differ,
    Point before, last;   // and the last two
    double length;        // of all lines so far
} Trail;

// Read the operations that begin at `from` or behind it and before `to`. False without memory.
bool roll_read(Roll *r, Bytes text, size_t from, size_t to);
// Leave out the path in which it ends.
void roll_cut(Roll *r);
// Go on with a path in this roll, and find out where it ends. False if it does not go on there.
// If lengths count, `scale` tells how many pixels one is.
bool roll_follow(Roll *r, Trail *t, double scale);
// A place behind `at` where an operation probably begins: after one that ends a mark, if there is one near.
size_t roll_seam(Bytes text, size_t at);
// What the text will do with a path that is not finished there: how it is painted, 0 if that does
// not follow any more, or -1 if something else comes first.
int roll_fate(Bytes text, size_t at);
// The first byte from `p` on which belongs neither to a number nor to an operator that makes a path
const Byte *path_stops(const Byte *p, const Byte *end);

static inline const Word *ring_end(const Word *w)
{ return w + 1 + 2 * w->n + (w->flag & BENT ? (w->n + 63) / 64 : 0); }
// Whether point i of a ring and the next two belong to a curve
static inline bool ring_bends(const Word *w, int i)
{ return (w->flag & BENT) && (w[1 + 2 * w->n + i / 64].bits >> i % 64 & 1); }
// So many chords stay within a fortieth of a pixel of a curve.
static inline int curve_chords(double scale, Point a, Point b, Point c, Point d)
{
    const double u = hypot(a.x - 2 * b.x + c.x, a.y - 2 * b.y + c.y);
    const double v = hypot(b.x - 2 * c.x + d.x, b.y - 2 * c.y + d.y);
    return (int)ceil(sqrt(30 * fmin(scale * fmax(u, v), 1e5)));
}
// How far a curve goes up to t, from where it begins
static inline Point curve_way(Point a, Point b, Point c, Point d, double t)
{
    const double u = 1 - t, q = 3 * u * u * t, r = 3 * u * t * t, s = t * t * t;
    return (Point){q * (b.x - a.x) + r * (c.x - a.x) + s * (d.x - a.x),
                   q * (b.y - a.y) + r * (c.y - a.y) + s * (d.y - a.y)};
}
static inline const Word *roll_next(const Word *w)
{
    switch (w->kind) {
    case RING: return ring_end(w);
    case RECT: return w + 5;
    case TURN: return w + 7;
    case SET: return w + 2;
    case TINT: return w + 1 + w->n;
    case DASHES: return w + 2 + w->n;
    default: return w + 1;
    }
}
// Behind the last word. A roll without words may have no place for them.
static inline const Word *roll_end(const Roll *r) { return r->n ? r->w + r->n : r->w; }
