// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "paint.h"

// The next marks in a list that lie under a long chain of clips, one inside the other. Without marks
// there is no such chain up to where it says.
typedef struct {
    int begin, marks;
    bool wide;     // some of them have left many of the clips again
    bool tangled;  // some have left clips again, and some have no area in one colour
    int parted;    // up to here marks that have left many do not belong together
    int deep;      // the first mark under very many clips, from where it was looked for last
    bool inner;    // these marks lie in such a chain already, where two clips are enough
} Chain;

// Some marks have no area in one colour, like pictures. Somebody else paints them, together with others, on a
// picture of what lies inside of a clip: neither this one nor those around it count. Only the box matters.
typedef struct {
    bool (*paint)(void *arg, Frame *im, const Placed *ops, int count, const Clip *inside, Box part);
    void *arg;
} Others;

// Look for the next one from mark i on. All other fields are 0 at first.
void nest_find(Chain *c, const Placed *ops, int count, int i);

// Paint them with exact areas, and go on behind them. If it cannot be done the frame stays as it is, and the
// chain ends there or has to be looked for again, for fewer marks.
bool nest_paint(Pool *pool, Frame *im, const Placed *ops, Chain *c, Others others);
