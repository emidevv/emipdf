// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "press.h"

// The colour engine that the library brings, set up as the library does it for a relative
// colorimetric conversion with black point compensation, but not on a grid.
void *lcms2mt_cmsCreateContext(void *plugin, void *user);
void lcms2mt_cmsDeleteContext(void *context);
void *lcms2mt_cmsOpenProfileFromMem(void *context, const void *data, uint32_t len);
int lcms2mt_cmsCloseProfile(void *context, void *profile);
uint32_t lcms2mt_cmsFormatterForColorspaceOfProfile(void *context, void *profile, uint32_t bytes, int real);
void *lcms2mt_cmsCreateTransform(void *context, void *from, uint32_t in, void *to, uint32_t out, uint32_t intent,
                                 uint32_t flags);
void lcms2mt_cmsDoTransform(void *context, void *transform, const void *in, void *out, uint32_t count);

typedef struct {
    void *context, *transform;
} Engine;

static inline bool engine_open(Engine *e, Bytes inks, Bytes screen)
{
    enum { RELATIVE = 1, UNCACHED = 0x40, DIRECT = 0x100, BLACK_POINT = 0x2000 };
    void *c = e->context = lcms2mt_cmsCreateContext(NULL, NULL);
    void *from = c ? lcms2mt_cmsOpenProfileFromMem(c, inks.data, (uint32_t)inks.len) : NULL;
    void *to = c ? lcms2mt_cmsOpenProfileFromMem(c, screen.data, (uint32_t)screen.len) : NULL;
    e->transform = !from || !to
                       ? NULL
                       : lcms2mt_cmsCreateTransform(c, from, lcms2mt_cmsFormatterForColorspaceOfProfile(c, from, 2, 0),
                                                    to, lcms2mt_cmsFormatterForColorspaceOfProfile(c, to, 2, 0),
                                                    RELATIVE, UNCACHED | DIRECT | BLACK_POINT);
    if (from) lcms2mt_cmsCloseProfile(c, from);
    if (to) lcms2mt_cmsCloseProfile(c, to);
    if (!e->transform && c) lcms2mt_cmsDeleteContext(c);
    return e->transform;
}

// Paper is white, but for the rounding of the tables.
static inline uint64_t press_pack(int node, const uint16_t *rgb)
{
    enum { NEAR = 65535 - 64 };
    if (!node && rgb[0] > NEAR && rgb[1] > NEAR && rgb[2] > NEAR) return (UINT64_C(1) << 49) - 1;
    return UINT64_C(1) << 48 | (uint64_t)rgb[2] << 32 | (uint64_t)rgb[1] << 16 | rgb[0];
}

static inline void press_inks(int node, uint16_t *ink)
{
    for (int j = 3; j >= 0; --j, node /= PRESS_SIDE)
        ink[j] = (uint16_t)((node % PRESS_SIDE * 65535 + 8) / (PRESS_SIDE - 1));
}

static inline uint64_t engine_node(const Engine *e, int node)
{
    uint16_t ink[4], rgb[3];
    press_inks(node, ink);
    lcms2mt_cmsDoTransform(e->context, e->transform, ink, rgb, 1);
    return press_pack(node, rgb);
}
