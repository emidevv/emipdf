// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "blend.h"

// Stack consecutive type 4 and type 5 DeviceRGB triangle shadings in page order.
// A luminosity mask that draws the same mesh at the same transform shares
// its exact subpixel samples. A finishing stack uses premultiplied page
// samples (NULL for transparent black) and adds the paper last. Other
// stacks read the current opaque frame. Unsupported functions return false.
bool mesh_layers(File *file, Frame *im, const Placed *ops, int count, bool finish, const BlendPixel *backdrop);
// A shading of any type on the page, and one as the pattern of a mark.
bool shade_layer(File *file, Frame *im, const Placed *op);
bool shade_pattern(File *file, Frame *im, const Placed *op);
// A shading of any type and colour space on premultiplied samples, in all of the clip or
// as a pattern within the mark.
bool shade_window(File *file, BlendPixel *out, int w, int h, const Placed *op, Obj shading, Matrix ctm, bool pattern);

// A shading of type 1 to 3 that threads can paint in parts, without the file. The arena has to live as long. Marks
// often share a shading: what is loaded for one of them serves the others, too, until all are dropped together.
typedef struct ShadeStrip ShadeStrip;
enum { LAST_SHADES = 16 };
ShadeStrip *shade_strip_prepare(File *file, Arena *arena, const Placed *op, Obj shading, Matrix ctm, bool pattern,
                                int w, int h, const ShadeStrip *last[LAST_SHADES]);
bool shade_strip_paint(const ShadeStrip *s, BlendPixel *out, int slot, int wx, int wy, int ww, int wh);
void shade_strip_drop(ShadeStrip *s);
