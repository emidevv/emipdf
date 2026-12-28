// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
// The decoder for JPEG 2000 that is in libmupdf-third, for comparisons. These are declarations from
// openjpeg.h of OpenJPEG 2.x with MuPDF's prefix; that header is not installed with MuPDF's own.
/*
* The copyright in this software is being made available under the 2-clauses
* BSD License, included below. This software may be subject to other third
* party and contributor rights, including patent rights, and no such rights
* are granted under this license.
*
* Copyright (c) 2002-2014, Universite catholique de Louvain (UCL), Belgium
* Copyright (c) 2002-2014, Professor Benoit Macq
* Copyright (c) 2001-2003, David Janssens
* Copyright (c) 2002-2003, Yannick Verschueren
* Copyright (c) 2003-2007, Francois-Olivier Devaux
* Copyright (c) 2003-2014, Antonin Descampe
* Copyright (c) 2005, Herve Drolon, FreeImage Team
* Copyright (c) 2006-2007, Parvatha Elangovan
* Copyright (c) 2008, Jerome Fimes, Communications & Systemes <jerome.fimes@c-s.fr>
* Copyright (c) 2010-2011, Kaori Hagihara
* Copyright (c) 2011-2012, Centre National d'Etudes Spatiales (CNES), France
* Copyright (c) 2012, CS Systemes d'Information, France
* All rights reserved.
*
* Redistribution and use in source and binary forms, with or without
* modification, are permitted provided that the following conditions
* are met:
* 1. Redistributions of source code must retain the above copyright
*    notice, this list of conditions and the following disclaimer.
* 2. Redistributions in binary form must reproduce the above copyright
*    notice, this list of conditions and the following disclaimer in the
*    documentation and/or other materials provided with the distribution.
*
* THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS `AS IS'
* AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
* IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
* ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
* LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
* CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
* SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
* INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
* CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
* ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
* POSSIBILITY OF SUCH DAMAGE.
*/
#include "../src/memory.h"
#include <string.h>

enum COLOR_SPACE {
    OPJ_CLRSPC_UNKNOWN = -1,
    OPJ_CLRSPC_UNSPECIFIED,
    OPJ_CLRSPC_SRGB,
    OPJ_CLRSPC_GRAY,
    OPJ_CLRSPC_SYCC,
    OPJ_CLRSPC_EYCC,
    OPJ_CLRSPC_CMYK
};
enum CODEC_FORMAT { OPJ_CODEC_UNKNOWN = -1, OPJ_CODEC_J2K, OPJ_CODEC_JPT, OPJ_CODEC_JP2, OPJ_CODEC_JPP, OPJ_CODEC_JPX };
struct opj_dparameters {
    uint32_t cp_reduce, cp_layer;
    char infile[4096], outfile[4096];
    int decod_format, cod_format;
    uint32_t DA_x0, DA_x1, DA_y0, DA_y1;
    int m_verbose;
    uint32_t tile_index, nb_tile_to_decode;
    int jpwl_correct, jpwl_exp_comps, jpwl_max_tiles;
    unsigned flags;
};
struct opj_image_comp {
    uint32_t dx, dy, w, h, x0, y0, prec, bpp, sgnd, resno_decoded, factor;
    int32_t *data;
    uint16_t alpha;
};
struct opj_image {
    uint32_t x0, y0, x1, y1, numcomps;
    enum COLOR_SPACE color_space;
    struct opj_image_comp *comps;
    Byte *icc_profile_buf;
    uint32_t icc_profile_len;
};
typedef void *opj_codec_t;
typedef void *opj_stream_t;

opj_codec_t *fz_opj_create_decompress(enum CODEC_FORMAT);
void fz_opj_destroy_codec(opj_codec_t *);
void fz_opj_set_default_decoder_parameters(struct opj_dparameters *);
int fz_opj_setup_decoder(opj_codec_t *, struct opj_dparameters *);
opj_stream_t *fz_opj_stream_default_create(int);
void fz_opj_stream_destroy(opj_stream_t *);
void fz_opj_stream_set_user_data(opj_stream_t *, void *, void (*)(void *));
void fz_opj_stream_set_user_data_length(opj_stream_t *, uint64_t);
void fz_opj_stream_set_read_function(opj_stream_t *, size_t (*)(void *, size_t, void *));
void fz_opj_stream_set_skip_function(opj_stream_t *, int64_t (*)(int64_t, void *));
void fz_opj_stream_set_seek_function(opj_stream_t *, int (*)(int64_t, void *));
int fz_opj_read_header(opj_stream_t *, opj_codec_t *, struct opj_image **);
int fz_opj_decode(opj_codec_t *, opj_stream_t *, struct opj_image *);
void fz_opj_image_destroy(struct opj_image *);

typedef struct {
    const Byte *src;
    size_t size, pos;
} JpxInput;

static size_t jpx_read(void *out, size_t count, void *arg)
{
    JpxInput *s = arg;
    size_t left = s->size - s->pos;
    if (!left) return SIZE_MAX;
    if (count > left) count = left;
    memcpy(out, s->src + s->pos, count);
    s->pos += count;
    return count;
}

static int64_t jpx_skip(int64_t delta, void *arg)
{
    JpxInput *s = arg;
    if (delta < 0 || (uint64_t)delta > s->size - s->pos) return -1;
    s->pos += (size_t)delta;
    return delta;
}

static int jpx_seek(int64_t pos, void *arg)
{
    JpxInput *s = arg;
    if (pos < 0 || (uint64_t)pos > s->size) return 0;
    s->pos = (size_t)pos;
    return 1;
}

// The caller holds the lock of Fitz, so that its allocator is used, and nothing here may throw. A
// picture with an indexed colour space wants the values themselves, not the palette of the file.
static struct opj_image *read_level(JpxInput *input, int level, bool indexed)
{
    enum CODEC_FORMAT format = input->src[0] == 255 && input->src[1] == 79 ? OPJ_CODEC_J2K : OPJ_CODEC_JP2;
    opj_codec_t *codec = fz_opj_create_decompress(format);
    if (!codec) return NULL;
    opj_stream_t *stream = fz_opj_stream_default_create(1);
    struct opj_image *img = NULL;
    if (stream) {
        struct opj_dparameters params;
        fz_opj_set_default_decoder_parameters(&params);
        params.cp_reduce = level;
        params.flags |= indexed;  // OPJ_DPARAMETERS_IGNORE_PCLR_CMAP_CDEF_FLAG
        fz_opj_stream_set_user_data(stream, input, NULL);
        fz_opj_stream_set_user_data_length(stream, input->size);
        fz_opj_stream_set_read_function(stream, jpx_read);
        fz_opj_stream_set_skip_function(stream, jpx_skip);
        fz_opj_stream_set_seek_function(stream, jpx_seek);
        if (!fz_opj_setup_decoder(codec, &params) || !fz_opj_read_header(stream, codec, &img) || !img || img->x0 ||
            img->y0 || img->numcomps > 32 || !fz_opj_decode(codec, stream, img)) {
            if (img) fz_opj_image_destroy(img);
            img = NULL;
        }
        fz_opj_stream_destroy(stream);
    }
    fz_opj_destroy_codec(codec);
    return img;
}

