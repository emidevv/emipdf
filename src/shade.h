// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "tint.h"

// A function-based shading in its own domain. Sample arrays in the
// caller's coordinate system, returning a per-sample domain mask.
typedef struct {
    Function *fn;  // NULL if it takes more than one program to device RGB
    Tint tint;
    Arena arena;
    Matrix local, inverse;
    double domain[4];
    Box box;
    bool boxed;
} Shader;
bool shader_load(Shader *s, File *file, Obj resource);
void shader_drop(Shader *s);
Registers *shader_bank(const Shader *s);  // for each thread. NULL if there is no memory
bool shader_sample(const Shader *s, Registers *bank, const Point *points, int n, double (*colors)[3], bool *inside);
