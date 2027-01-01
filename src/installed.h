// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "common.h"

// The TrueType fonts that are installed on this machine. A document that does not
// bring a font means the one of this name, and other viewers show that.
typedef struct Installed Installed;
// The program of the font with this name, or nothing. The folders are read at the
// first call. What was found stays in memory until the list is dropped.
Bytes installed_font(Installed **all, const char *name);
// Local alternatives to an unembedded Japanese Gothic face, when present.
typedef enum { GOTHIC_REGULAR, GOTHIC_MEDIUM, GOTHIC_BOLD, GOTHIC_FACES } Gothic;
Bytes installed_gothic(Installed **all, Gothic style);
// A simplified Chinese Song face for a horizontal GB1 font.
Bytes installed_song(Installed **all);
// An exact standard face from a supported system collection, when available.
Bytes standard_program(Installed **all, const char *name);
void installed_drop(Installed *all);
