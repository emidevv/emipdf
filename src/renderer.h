// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "common.h"

// A native page attempt either returns a packed frame or leaves im->data NULL.
typedef struct Renderer Renderer;
Renderer *renderer_open(Bytes file, int *count);
bool render_page(Renderer *r, int number, int side, Frame *im);
void renderer_close(Renderer *r);
