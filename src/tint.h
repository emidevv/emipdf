// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "func.h"
#include "paint.h"

// From the values of shadings, pictures and spot colours to device RGB, by PDF
// functions of every type and all colour spaces.
enum { MAX_PARTS = 32 };         // colour components, or outputs of a function
typedef struct Formula Formula;  // a PDF function, or an array of them
typedef struct Space Space;      // a colour space with its way to device RGB
typedef struct {
    Formula *fn;  // NULL if the values are colour components
    const Space *space;
    int inputs, parts;  // values taken, and components of the space
    bool linear;        // the way from the values to RGB is affine
    int slots;          // registers for its programs, once they are translated
} Tint;
bool tint_load(Tint *t, Arena *arena, File *file, Obj shading, int inputs);
// A colour space by itself, for samples whose largest value is top. decode
// gets the range that they span in each component. Returns 0 for a space
// that cannot be read, 1 if a function makes the colours, which can jump, 2
// for an indexed one, whose samples have no order, and 3 for a smooth space.
int space_tint(Tint *t, Arena *arena, File *file, Obj space, double top, double *decode);
void tint_color(const Tint *t, const double *values, float *rgb);
bool tint_try(const Tint *t, const double *values, float *rgb);
// The same for many points, with a column for each input. Translate the programs of a tint once, and make a bank for
// each thread. Without a bank, as if there is no program, the points go one after another. The fourth number stays.
void tint_translate(Tint *t, Arena *arena);
Registers *tint_bank(const Tint *t);
bool tint_row(const Tint *t, Registers *bank, const double *const *in, int count, float (*rgb)[4]);
struct Press *tint_press(const Tint *t);  // if its values are nothing but the inks of one
// Like numbers(), but elements may be references. Returns the count.
int number_list(File *file, Obj array, double *out, int max);
// The /Range of a Lab space as two ascending pairs. A pair that is missing or damaged is -100 to 100.
void lab_range(File *file, Obj space, double range[4]);

// A function of one input as a table that can be integrated over a pixel.
typedef struct {
    float lo[3], hi[3];
} Piece;
typedef struct {
    int n, buckets;                 // pieces, and entries of the index
    double *at;                     // n+1 ascending knots from 0 to 1
    Piece *piece;                   // colour after its first and before its last knot
    double (*sum)[3], (*twice)[3];  // first and second integral up to each knot
    int *bucket;
    float end[2][3];  // colours at both ends, for /Extend
} Curve;
bool curve_build(Curve *c, Arena *arena, const Tint *t, double lo, double hi, Pool *pool);
bool curve_copy(Curve *c, Arena *arena, const Curve *from);
void curve_color(const Curve *c, double s, float *rgb);
void curve_samples(const Curve *c, const double *s, int n, float *rgba);  // the mean, without colour for a NaN
void curve_mean(const Curve *c, double s, double a, double b, const bool *extend, float *rgba);
// The parameters of some pixels in a row, and how much they change from the centre of each one to its sides.
enum { COURSE = 128 };
typedef struct {
    double s[COURSE], a[COURSE], b[COURSE];
} Course;
void curve_row(const Curve *c, const Course *v, int n, const bool *extend, float (*rgba)[4]);

// Colour tables made by a colour engine: grid^components RGB entries, the
// first component varying fastest. For four inks there is press.c. Tests link
// gradient.c without these.
extern bool (*profile_table)(Bytes icc, int components, int grid, float *rgb);
extern struct Press *(*ink_open)(File *file, Obj profile);
extern void (*ink_color)(struct Press *p, const double *ink, double *rgb);
