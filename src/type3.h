// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "text.h"

// Resolve an uncolored Type 3 procedure to one nonzero-filled outline.
// width is the unscaled PDF width. A failed parse never publishes a glyph.
bool type3_outline(Bytes program, Matrix font_matrix, double width, Arena *arena, Glyph *glyph);
