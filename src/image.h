// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "paint.h"
#include "codec.h"

// Red, green and blue by opacity, and opacity, for sums and to keep.
typedef float Four __attribute__((vector_size(16)));
typedef uint16_t Fine __attribute__((vector_size(8)));

// Area resampling for axis-aligned, minified RGB8 XObjects. Consume the
// source in scan order, keeping two decoded rows and a pair of accumulators.
bool image_layer(File *file, Frame *im, const Placed *op);
// Paint a run of consecutive disjoint small images in parallel. Stop before
// any later image that might cover a mark still waiting to be painted.
// Returns how many ops were painted, 0 to fall back to image_layer, or -1 on error.
int image_run(File *file, Frame *im, const Placed *ops, int count, const Box *waiting, int nwaiting);
// Fill a box with a pattern whose cell is a picture and nothing else. Nothing is
// painted if it returns false.
bool image_repeat(File *file, Frame *im, const Program *pattern, Matrix world, Box clip, double alpha);
// A picture that is still decoded, until the next one is painted, or NULL.
const DecodedImage *image_kept(File *file, Obj d, const DecodedMask **mask);
// A picture on its own in so many pixels: what is to be mixed, or colours, and
// how much of them is seen, if that is not all.
typedef struct {
    int w, h;
    Byte *rgb, *veil;
    Fine *mixed;
} Cutout;
bool image_cutout(File *file, const Placed *op, const DecodedImage *img, const DecodedMask *mask, Cutout *c);
void image_lay(Pool *pool, Frame *im, const Cutout *c, int x, int y, const Byte *cover, double alpha, Blend mode);
bool image_cover(Pool *pool, const Placed *op, int x, int y, int w, int h, Byte *cover);
// Reuse a few decoded XObjects while compositing one page. Pass a
// null-initialized cache and release it before the source file changes.
typedef struct PlaneCache PlaneCache;
typedef struct ImagePlane ImagePlane;
// The same picture on two pages of one size
bool image_papers(File *file, Frame *im, Frame *other, const Placed *op, PlaneCache **cache);
// Prepare an immutable decoded plane on the main thread for thread-safe
// parallel strip rendering via image_draw_plane(). Never evicts prior entries.
const ImagePlane *image_prepare_plane(File *file, const Placed *op, PlaneCache **cache, bool *opaque);
bool image_draw_plane(Frame *im, const Placed *op, const ImagePlane *plane);
void image_cache_drop(PlaneCache *cache);
// Everything else that a picture can be, in fallback.c: other codecs, colour
// spaces, masks and positions. Nothing is painted if it returns false. If there is another page of
// the same size, it gets the same.
bool picture_layer(File *file, Frame *im, Frame *other, const Placed *op);
// Like inline_samples, with filters, short names and named colour spaces, and with other ones for
// DeviceGray, DeviceRGB and DeviceCMYK where there are any.
struct Samples *inline_picture(File *file, Arena *arena, Lexer *s, Obj resources, const Obj stead[3]);
