// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "memory.h"
#include <mupdf/fitz.h>

#if (defined(__APPLE__) || defined(__unix__)) && !HAVE_SIGSETJMP
#error "the layout of fz_context differs from the library's: compile with -std=gnu11"
#endif

// All that the library allocates, inside its store or not, counts with ours.
static void *fitz_alloc(void *ctx, size_t n)
{
    (void)ctx;
    return mem_library(NULL, n);
}
static void *fitz_resize(void *ctx, void *p, size_t n)
{
    (void)ctx;
    return mem_library(p, n);
}
static void fitz_free(void *ctx, void *p)
{
    (void)ctx;
    mem_free(p);
}
static void fitz_quiet(void *ctx, const char *s)
{
    (void)ctx;
    (void)s;
}

static inline fz_context *fitz_store(fz_alloc_context *allocator, size_t store)
{
    *allocator = (fz_alloc_context){mem_budget(), fitz_alloc, fitz_resize, fitz_free};
    fz_context *ctx = fz_new_context(allocator, NULL, store);
    fz_var(ctx);  // Can be inlined into a caller using fz_try.
    if (ctx) {
        fz_set_warning_callback(ctx, fitz_quiet, NULL);
        fz_set_error_callback(ctx, fitz_quiet, NULL);
    }
    return ctx;
}

static inline fz_context *native_fitz(fz_alloc_context *allocator) { return fitz_store(allocator, 16u << 20); }

// Give the draw device our own shadings (mesh.c).
void shade_shapes(fz_device *dev);
