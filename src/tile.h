// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "paint.h"

// Render a colored, opaque tiling pattern over one nonzero or even-odd path.
// Nested patterns use the default space of their containing cell.
bool tile_fill(Pool *pool, Frame *im, const Placed *op);
