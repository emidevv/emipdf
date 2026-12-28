// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "paint.h"

// The page is an isolated group. Before an opaque paint covers the full
// page, blend modes need alpha as well as color. Composite bounded vector
// groups from transparent black and put white paper under the result once.
bool transparency_required(List list, Box page);
// Forms with a function shading that only the compositor paints.
bool shader_stack(List list);
// Marks in the mode Difference over thin lines, which only the compositor keeps apart within a pixel.
bool fine_backdrop(List list);
// All of the page, or only a part of one that has been painted: some whole pixels.
bool transparency_page(File *file, Frame *im, List list, const Box *part);

// Replay a vector group on a copy of the exact destination window.
// On failure do not modify any pixel.
bool transparency_form(File *file, Frame *im, Placed op);

// What the transfer function of a soft mask makes of each of the 256 values of a light.
bool mask_table(File *file, Obj function, float lut[256]);

// Blend marks on what is there: on a page, or on white and black paper with the same marks. Returns how many are done.
// It can be asked again for the others, but 0 says that the first one is not for this painter.
int transparency_run(File *file, Frame *im, Frame *black, const Placed *marks, int count);
