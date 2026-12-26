// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "file.h"

// Compile a two-input, RGB-output calculator function into data-only
// instructions. Each worker owns a register bank.
#define FUNC_LANES 256
typedef struct Function Function;
typedef struct Registers Registers;
Function *function_compile(Bytes code, const double domain[4], const double range[6]);
Function *function_load(File *file, Obj function);
// Write an opaque RGBA span from finite, in-domain input coordinates.
// Return false when the caller should use the general evaluator.
bool function_row(const Function *f, Registers *bank, const double *u, const double *v, int count, float (*out)[4]);
// A mesh may interpolate one function input before color conversion.
Function *function_load_inputs(File *file, Obj function, int inputs);
void function_drop(Function *f);
// The bank is aligned to 32 bytes and owned by the caller.
Registers *registers_new(const Function *f);
void registers_drop(Registers *bank);
int function_cost(const Function *f);
bool evaluate(const Function *f, Registers *bank, const double *x, const double *y, int count, double (*rgb)[3]);
