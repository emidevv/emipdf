// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "paint.h"

// A one-input exponential interpolation function, shared by shading
// and spot-color conversion. Output is gray or RGB in the unit range.
typedef struct {
    double input[2], power, from[3], to[3], range[6];
} Ramp;
bool ramp_load(Ramp *r, File *file, Obj function, int channels);
Color ramp_sample(const Ramp *r, double input);

// Axial and strictly nested radial gradients in the shading coordinate
// system. A sample outside a non-extended end leaves the page untouched.
enum { RAMP_SEGMENTS = 16 };
typedef struct {
    bool radial, extend[2];
    Point start, delta;
    double radius, dr, divisor;
    double domain[2];
    Ramp ramp;
    int pieces;
    Ramp spans[RAMP_SEGMENTS];
    double edge[RAMP_SEGMENTS + 1], encode[2 * RAMP_SEGMENTS];
} Gradient;
bool gradient_load(Gradient *g, File *file, Obj shading);
bool gradient_sample(const Gradient *g, Point p, Color *color);
// Whether an axial or radial shading has a colour everywhere, and whether that is always the same.
bool shading_endless(File *file, Obj shading);
bool shading_even(File *file, Obj shading, Color *color);
