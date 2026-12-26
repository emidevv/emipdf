// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "common.h"
#include "memory.h"
#include "file.h"
#include "pool.h"

// The input mapping outlives this handle. Page numbers start at one.
typedef struct Fallback Fallback;
Fallback *fallback_open(Bytes file, int *pages);
bool fallback_page(Fallback *doc, int number, int side, Frame *im);
void fallback_close(Fallback *doc);
// A file whose cross-reference is damaged is written anew for the reader. The
// scan takes the last object of each number.
bool rewrite_file(Bytes file, Pool *pool, Anew *copy);
void anew_drop(Anew *copy);
