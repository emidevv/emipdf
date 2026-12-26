// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "content.h"

// Named non-device color spaces are resolved once per scene. Convert
// on the interpreter thread, before immutable RGB paints enter the list.
typedef struct ColorModel ColorModel;
ColorModel *color_model(Scene *s, Obj definition);
bool color_convert(ColorModel *space, const Obj *values, int count, Color *out);
// Does a space of one or three parts draw the same colors as the device?
bool color_plain(Scene *s, Obj definition, int parts);
void color_drop(ColorModel *list);
