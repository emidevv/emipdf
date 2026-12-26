// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "path.h"

// A flattened glyph at one text orientation, without size or translation.
// The two marginal area functions and the lower-left integral use the
// nonzero filled set. The caller owns all tables through the given arena.
typedef struct {
    Box box;
    double area, advance;
    struct Marginal *axis[2];
    bool valid;
} Micro;
bool micro_prepare(Micro *g, Arena *arena, Path path, Matrix orientation);
double micro_cut(const Micro *g, int axis, double coordinate);
double micro_corner(const Micro *g, double x, double y);
