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

// Prepared type 1-3 shading for parallel strip compositing without touching File.
typedef struct ShadeStrip ShadeStrip;
ShadeStrip *shade_strip_prepare(File *file, const Placed *op, Obj shading, Matrix ctm, bool pattern, int w, int h);
bool shade_strip_paint(ShadeStrip *ss, BlendPixel *out, int slot, int wx, int wy, int ww, int wh);
void shade_strip_drop(ShadeStrip *ss);
