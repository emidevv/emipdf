// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "content.h"

// Named non-device color spaces are resolved once per scene. Convert
// on the interpreter thread, before immutable RGB paints enter the list.
typedef struct ColorModel ColorModel;
ColorModel *color_model(Scene *s, Obj definition);
bool color_convert(ColorModel *space, const Obj *values, int count, Color *out);
int color_parts(const ColorModel *space);
// Whether many threads may convert at the same time.
bool color_shared(const ColorModel *space);
// Does a space of one or three parts draw the same colors as the device?
bool color_plain(Scene *s, Obj definition, int parts);
// Apply defaults from the current resources to a paint's colour space.
Obj color_remap(File *file, Obj space, const Obj defaults[3]);
void color_drop(Scene *s);
