// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "paint.h"

// Find the prefix of placed marks whose resources can be handled here.
// The ordinary painter takes over at the first unsupported mark. -n: n
// boxes of which some are painted again at their place are left to it.
int clip_run(const Placed *ops, int count);

// Resolve the run on the existing frame, combining mark and clip
// boundaries before pixel filtering. Return 1 on success, 0 to try
// another painter with the frame unchanged, 2 if only the amount of work
// speaks against this one, or -1 on rendering failure. spare is what is
// left of the work that a page may cost here beyond a share for each mark.
// This run takes at most so much of it.
enum { SPARE_WORK = 40000000, SOME_WORK = 2000000 };  // less than a second for one thread, and 40 ms
int clip_sequence(Pool *pool, Frame *im, const Placed *ops, int count, int64_t *spare, int64_t most);
// Direct joint sweep of one paint with long outlines. On failure neither
// the frame nor the page's spare work has been used.
bool clip_long(Frame *im, const Placed *op, int64_t *spare, int64_t most);
// A whole page of opaque paths with painted text clips.
bool clip_text(Pool *pool, Frame *im, const Placed *ops, int count, int64_t *spare);
// How many of the marks from a place on are painted from the front, where what is seen of a mark is what those after it
// leave open: opaque ones, most of them in a few clips, that lie over each other nearly everywhere, or 0. What comes
// before and after them is in no clip with them but boxes, as the edge of a clip must not be applied twice. So many
// have been seen. The box is around them.
int front_run(const Frame *im, const Placed *v, int from, int end, int *seen, Box *box);
// Nothing has been painted if that was too much work.
bool front_paint(Pool *pool, Frame *im, const Placed *ops, int count, Box box);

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
