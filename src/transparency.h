// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "paint.h"

// The page is an isolated group. Before an opaque paint covers the full
// page, blend modes need alpha as well as color. Composite bounded vector
// groups from transparent black and put white paper under the result once.
bool transparency_required(List list, Box page);
// Forms with a function shading that only the compositor paints.
bool shader_stack(List list);
// All of the page, or only a part of one that has been painted: some whole pixels.
bool transparency_page(File *file, Frame *im, List list, const Box *part);

// Replay a vector group on a copy of the exact destination window.
// On failure do not modify any pixel.
bool transparency_form(File *file, Frame *im, Placed op);

// Whether the marks of a plain form that have no opacity, blend mode or mask
// surely inherit those of the form.
bool unambiguous(File *file, const Program *form, const Ink *inherited, double stroke);

// Blend later marks on a background rendered over both white and black.
bool transparency_over(File *file, Frame *im, const Frame *black, List list);
