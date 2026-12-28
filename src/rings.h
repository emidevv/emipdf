// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "paint.h"

// Clips one inside the other, with one flat paint within each up to the next. The first ring is what lies
// around them all and has no clip.
typedef struct {
    const Clip *clip;
    float ink[4];  // red, green, blue, all multiplied by the last: opacity
} Ring;

// Paint them if there are many and their outlines go around some common point, once. The answer says how
// many of the clips that holds for, from the first one on, or 0 if there are few, or if it would take too
// much room.
int rings_paint(Pool *pool, Frame *im, Box window, Matrix base, const Ring *ring, int count);
