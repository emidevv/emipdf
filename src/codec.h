// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "samples.h"
#include "press.h"

// Normalized high-precision decoded image plane (top-down).
// rgb: w * h * 3 uint16_t values in [0, 65535] (unassociated RGB; NULL if stencil or empty).
// alpha: NULL if everywhere opaque (65535), else w * h uint16_t in [0, 65535].
typedef struct {
    int w, h;
    bool stencil;
    bool interpolate;
    bool empty;
    uint16_t *rgb;
    Byte *rgb8;  // Optional 8-bit unassociated RGB (w * h * 3 bytes); mutually exclusive with rgb/bits
    uint16_t *alpha;
    // Samples of one bit stay packed instead, in rows of so many bytes with
    // eight more behind the last, and with what a zero and a one stand for.
    Byte *bits;
    size_t stride;
    uint16_t two[2][4];
} DecodedImage;

// Soft mask or explicit ImageMask plane of any size (top-down). Samples
// of one bit stay packed in the same way, with the opacity of a zero and of a
// one. One of the two is nothing.
typedef struct {
    int w, h;
    uint16_t *alpha;
    Byte *bits;
    size_t stride;
    uint16_t two[2];
} DecodedMask;

static inline uint16_t mask_sample(const DecodedMask *m, size_t x, size_t y)
{ return m->bits ? m->two[m->bits[y * m->stride + (x >> 3)] >> (7 - (x & 7)) & 1] : m->alpha[y * (size_t)m->w + x]; }

// Before a file is closed. Another one can come to lie at its address.
void codec_forget(const File *file);

void decoded_image_free(DecodedImage *img);
void decoded_mask_free(DecodedMask *mask);

// Decode a PDF Image XObject (including all filter chains, 1/2/4/8/16-bit
// TIFF/PNG predictors, JPEG with standard 8x8 IDCT + fancy upsampling,
// CCITTFax, JPX, JBIG2, all color spaces, Decode, Matte, color-key Mask,
// explicit Mask XObject, and same- or different-size SMask).
// On success returns true; if img->empty is set, nothing is painted.
bool load_decoded_image(File *file, Obj resource, DecodedImage *img, DecodedMask *mask);
bool load_decoded_image_direct(File *file, Obj resource, DecodedImage *img, DecodedMask *mask);
// The two halves of a picture with an ordinary soft mask of eight bits: its
// colours, and how much of each place is seen, a byte per sample. The mask is
// nothing if it hides nothing. False if the mask has something special.
bool load_colors(File *file, Obj resource, DecodedImage *img);
bool load_veil(File *file, Obj resource, Buffer *samples, int *w, int *h);

// Convert an inline Samples object (including 16-bit, CMYK, and deferred
// CCITT/DCT inline streams) into a DecodedImage.
bool decode_inline_image(File *file, const Samples *s, DecodedImage *img);

// Parallel strip-streaming JPEG decode:
//   - on_strip(ctx, slot_id, y0, nrows, rows) may run on worker threads for
//     distinct slot_id in [0, max_slots) (delivering one or more contiguous
//     row blocks inside the strip; `rows` is scratch storage owned by that
//     slot and may be transformed in place).
//   - on_merge(ctx, slot_id, y0, nrows) runs strictly in ascending y0 order on
//     the owner thread after all on_strip calls for that strip complete.
enum { CODEC_JPEG_MAX_SLOTS = 10, CODEC_JPEG_PAR_MIN = 60000 };
// A picture is worth several threads for its data or for its samples. Those of four inks cost the most.
static inline bool codec_jpeg_large(size_t bytes, int w, int h, int n)
{
    const uint64_t samples = (uint64_t)w * (uint64_t)h;
    return (bytes >= CODEC_JPEG_PAR_MIN && samples >= 1u << 16) || samples * (n == 4 ? 16 : 1) >= 1u << 18;
}
typedef bool (*JpegStripFn)(void *ctx, int slot_id, int y0, int nrows, Byte *rows);
typedef bool (*JpegMergeFn)(void *ctx, int slot_id, int y0, int nrows);
typedef struct {
    int scale_div;         // 1, 2, 4, or 8 (exact block-average IDCT scale)
    int clip_x0, clip_x1;  // visible scaled columns [clip_x0, clip_x1); <=0 => full width
    int clip_y0, clip_y1;  // visible scaled rows [clip_y0, clip_y1); <=0 => full height
    // Set before the rows of a scan are handed out. How many there are before an error depends on the threads.
    bool *begun;
} JpegStreamOpts;
bool codec_jpeg_streamable(Bytes raw, int w, int h, int n);
// Returns true if the JPEG header/stream is definitely impossible or hostile
// (e.g., dimensions impossible for the byte count, or excessive scan count).
bool codec_jpeg_unreasonable(Bytes raw, int w, int h, int n);
bool codec_decode_jpeg_stream(Bytes raw, int w, int h, int n, int color_transform, const JpegStreamOpts *opts,
                              JpegStripFn on_strip, JpegMergeFn on_merge, int max_slots, void *ctx, Pool *pool);

// Refcounted native ICC.1 Matrix-TRC profile for streaming 8-bit RGB/Gray
// color conversion without per-call Fitz contexts.
typedef struct IccNative IccNative;
IccNative *codec_icc_acquire(File *f, Obj cs_obj, int *out_n);
void codec_icc_release(IccNative *nat);
void codec_icc_apply_u8_inplace(const IccNative *nat, Byte *buf, int count);

// Load an Indexed color space palette (with optional Decode applied) into
// 16-bit and 8-bit RGB tables. Sets *all_u8 = true when every entry is an
// exact 8-bit multiple (q == b * 257).
bool codec_indexed_palette(File *f, Obj cs_obj, int bpc, Obj decode_obj, uint16_t pal16[256][3], Byte pal8[256][3],
                           bool *all_u8);

// Convert one row of interleaved 8-bit DeviceCMYK to interleaved 8-bit RGB
// (with optional per-channel 8-bit Decode LUT).
struct Press;
void codec_cmyk_row_u8(struct Press *press, const Byte *src, Byte *dst, int w, const Byte decode_lut[4][256]);
