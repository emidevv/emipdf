// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "paint.h"

// Draw an isolated RGB group or an ungrouped sequence of vector paints.
// Shared subgraphs are stored as premultiplied images in form coordinates.
// Returns false if any layer, blend operation, or mask cannot be represented.
bool blend_form(File *file, Frame *im, const Placed *op);

// Whether expanding this form repeats a function-based shading.
bool repeated_field(File *file, const Placed *op);

// Project a large isolated group once onto two opaque backdrops.
bool blend_pair(File *file, Frame *im, Frame *second, const Placed *op);

// Composite a run of repeated, independent groups with a shared atlas.
// Positive counts were painted. A negative count is the length of a
// rejected run that should be replayed normally (zero rejects one).
int blend_run(File *file, Frame *im, const Placed *ops, int count);

// Composite a solid vector mark with a blend mode or a vector soft mask.
// The mask's transfer function applies even where its group has zero alpha.
bool blend_shape(File *file, Frame *im, const Placed *op);

// Blend one unassociated RGB sample onto an opaque backdrop.
Color blend_rgb(Color backdrop, Color source, double alpha, Blend mode);

// Premultiplied samples support a transparent initial backdrop. Soft mask
// rendering uses a black-initialized RGB surface and a separate transfer.
typedef struct {
    float r, g, b, a;
} BlendPixel;
BlendPixel blend_over(BlendPixel d, BlendPixel s, Blend mode);
bool blend_mask(File *file, Frame *dest, Ink ink, Matrix base, float lut[256]);
// The light of a soft mask is that of its group on this colour. True if the group is
// grey. Any other is mixed in RGB, as pages are.
bool mask_paper(File *file, Ink ink, double paper[3]);

// Paint a prefix of translated outlines with one brush. A null file
// requests the white coverage mask used by the pattern compositor.
typedef bool (*BlendTile)(Pool *, Frame *, const Placed *);
int blend_stencils(File *file, Frame *im, const Placed *ops, int count, BlendTile tile_paint);
