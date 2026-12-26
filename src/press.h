// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "file.h"

// The colours of four inks on a screen: DeviceCMYK's, or those of a profile. They are kept at the
// nodes of a grid with so many on a side, and lie on straight lines between them.
enum { PRESS_SIDE = 17, PRESS_NODES = PRESS_SIDE * PRESS_SIDE * PRESS_SIDE * PRESS_SIDE };
typedef struct Press Press;

// The press of a profile, which is a stream of the file, or DeviceCMYK's without one, which is that
// of the file's output intent if it has one for four inks. It stays to the end of the process. NULL
// if it is no profile for four inks. Only for the thread of the file.
Press *press_open(File *file, Obj profile);
// Any thread may ask. Inks and colours are from 0 to 1.
void press_color(Press *p, const double *ink, double *rgb);
// Pixels with a byte for each ink.
void press_row(Press *p, const Byte *ink, uint16_t *rgb, int count);
// Pixels with a byte for each ink straight to 8-bit RGB; optional per-channel Decode LUT.
// Safe in-place when rgb <= ink.
void press_row_u8(Press *p, const Byte *ink, Byte *rgb, int count, const Byte decode_lut[4][256]);

// Written by grid.c while the renderer is built: DeviceCMYK's nodes, three times 16 bits with a one
// before them, and the profile of the screen.
extern const uint64_t press_device[PRESS_NODES];
extern const Byte press_screen[];
extern const uint32_t press_screen_size;
