// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "paint.h"

// Estimate the mean number of active edges from the projected control
// polygon. Large populations make explicit crossing enumeration costly.
bool sweep_preferred(const Placed *op);
// General signed winding sweep for dense self-intersecting paths. Endpoints
// are retained in double precision until a scanline intersection is known.
bool sweep_fill(Pool *pool, Frame *im, const Placed *op);
