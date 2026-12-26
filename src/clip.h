// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "paint.h"

// Validate and paint complete streams of nested covering fills or
// axial rectangular clips. On rejection the caller can interpret afresh.
bool clip_page(File *file, const Page *page, Frame *im);

// Find the prefix of placed marks whose resources can be handled here.
// The ordinary painter takes over at the first unsupported mark.
int clip_run(const Placed *ops, int count);

// Resolve the run on the existing frame, combining mark and clip
// boundaries before pixel filtering. Return 1 on success, 0 to try
// another painter with the frame unchanged, 2 if only the amount of work
// speaks against this one, or -1 on rendering failure.
int clip_sequence(Pool *pool, Frame *im, const Placed *ops, int count);

// Compact disjoint translated clip groups for this list only. Complete
// their pixels after the retained groups have been painted successfully.
typedef struct Copies Copies;
Copies *clip_copies(const Frame *im, List *list, Arena *arena, bool clear);
void clip_complete(Frame *im, const Copies *copies);

// Signed segments of a compound fill. Can the nonzero fill of these
// segments be united with loops of the given orientation?
typedef struct {
    Point p, q;
    int weight, turn;
} ClipEdge;
bool clip_orientation(const ClipEdge *edges, int count, int sign);
