// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "draw.h"
#include "file.h"

// Most pictures on a page with many are too small to share one among the
// threads. They are made ahead of their turn, each by one thread, and stay for
// the next pages: slides and brochures show the same ones again.
typedef struct Album Album;
// Paint the picture at a place of the list. 1: done, 0: it is up to the caller. The album begins as
// NULL and belongs to this list and frame.
int album_picture(Album **album, File *file, Frame *im, const Placed *v, int i, int n);
void album_drop(Album *album);
