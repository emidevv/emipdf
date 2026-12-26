// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "paint.h"

// A per-document snapshot of the opaque page through a leading form.
// All geometry, placement, colors, clip bounds and dimensions must match.
// A non-NULL result replaces exactly list.prefix operations on white.
typedef struct Backdrop Backdrop;
const Byte *backdrop(Backdrop **slot, Pool *pool, const Frame *im, List list);
void backdrop_drop(Backdrop *cache);
