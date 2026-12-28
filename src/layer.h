// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "content.h"
#include "pool.h"

// What marks are painted on: a page, which is opaque, or nothing at all. What begins with
// nothing is painted twice, on white and on black paper. On black it is the colour of the marks
// times their opacity, and the difference between the two is what still shows through.
typedef struct {
    Frame white, black;  // black has no data on a page
} Sheet;

// Marks that were painted by themselves, over a window of the sheet that lies below them.
typedef struct {
    Sheet below, marks;
    int x0, y0;          // where the window begins
    Blend mode;
    float alpha;
    const float *cover;  // how much of each pixel is seen, NULL for all of it
    bool copied;         // they were painted on a copy of what lies below
    const Sheet *own;    // the same without blend modes and on nothing, if the copy has to be taken out again
} Layer;

// Begin with a copy of what lies below.
bool layer_copy(Pool *pool, const Layer *l);
// Put the marks where they belong. For Multiply over a page the marks on white paper are enough, for
// Screen and Exclusion those on black, which then take the place of the white ones.
bool layer_put(Pool *pool, const Layer *l);

// A mark in a knockout group, painted on what the group began with, for a window of the sheet of the group.
typedef struct {
    Sheet group, mark;
    const Sheet *ground;  // what the group began with, NULL for nothing
    int x0, y0;           // where the window begins in the group
    int left, top;        // and in the ground
    const float *shape;   // how much of each pixel belongs to the mark, however little of it is seen
} Knockout;
bool layer_knock(Pool *pool, const Knockout *k);

// How much of each pixel is covered: by white marks on black paper, or by marks on both papers.
bool layer_shape(Pool *pool, const Sheet *marks, float *cover);
// Multiply that with what a function makes of a light: of the luminosity of the white paper,
// or of the opacity of what is on both papers.
bool layer_light(Pool *pool, const Sheet *light, bool alpha, const float lut[256], float *cover);
