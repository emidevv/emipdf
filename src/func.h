// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "file.h"

// Compile calculator functions into data-only instructions. Each worker owns
// a register bank.
#define FUNC_LANES 256
typedef struct Function Function;
typedef struct Registers Registers;
// With m inputs and n outputs, up to 32 of each. Several programs with the same
// domain can each give an equal part of the outputs.
Function *function_compile_n(Bytes code, int m, int n, const double *domain, const double *range);
Function *function_compile_parts(const Bytes *code, int count, int m, int n, const double *domain, const double *range);
Function *function_load_n(File *file, Obj function, int m, int n);
// Take a column for each input, and write the outputs of each point in a row,
// `stride` numbers from one row to the next. False if a program breaks the
// rules of the stack for one of the points.
bool evaluate_n(const Function *f, Registers *bank, const double *const *in, int count, double *out, int stride);
// With two inputs and RGB as output.
Function *function_compile(Bytes code, const double domain[4], const double range[6]);
Function *function_load(File *file, Obj function);
// Write an opaque RGBA span from finite, in-domain input coordinates.
// Return false when the caller should use the general evaluator.
bool function_row(const Function *f, Registers *bank, const double *u, const double *v, int count, float (*out)[4]);
// A mesh may interpolate one function input before color conversion.
Function *function_load_inputs(File *file, Obj function, int inputs);
void function_drop(Function *f);
// The bank is aligned to 32 bytes and owned by the caller. One bank can serve
// several functions: a slot has room for a number for each of FUNC_LANES points.
int function_slots(const Function *f);
Registers *registers_make(int slots);
double *registers_at(Registers *bank, int slot);
Registers *registers_new(const Function *f);
void registers_drop(Registers *bank);
int function_cost(const Function *f);
size_t function_bytes(const Function *f);  // that it holds, about
bool evaluate(const Function *f, Registers *bank, const double *x, const double *y, int count, double (*rgb)[3]);
