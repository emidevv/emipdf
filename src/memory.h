// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "common.h"
#include <stdatomic.h>

// A budget owns a family of allocations and outlives every one of them.
// The same budget must be passed on resize and free. NULL selects the
// native shared budget. Zero bytes release the block and return NULL.
// refused is set when there is no memory for a block, and stays set.
typedef struct {
    size_t limit;
    _Atomic size_t used;
    atomic_bool refused;
} Budget;
void *budget_resize(Budget *owner, void *ptr, size_t bytes);
Budget *mem_budget(void);  // the shared one
// The same for the library, from the shared budget. Small blocks are never
// refused: without memory for them the function given here ends the program.
void *mem_library(void *ptr, size_t bytes);
void mem_at_end(void (*last_words)(void));
// Gives up the page that is being drawn: from now on there is no memory for it, and all who draw
// it end as if it were used up. Those who can go on for long without more ask whether it is over.
void mem_end_page(void);  // also from a signal handler
bool mem_page_over(void);
void mem_next_page(void);
// This becomes 1 then, and also when the library begins with what is kept for small blocks.
void mem_tell(int *flag);
// The main thread says where its stack begins. Whoever calls itself for what lies in each other in a file asks before
// the next call whether most of it is in use: with the sanitizers each call takes several times as much.
void mem_stack_begins(void);
bool mem_stack_over(void);

// All native allocations share one byte budget across workers. Return NULL on
// exhaustion. Buffers can grow. Arena addresses stay stable until reset.
void *mem_resize(void *ptr, size_t count, size_t size);
static inline void *mem_new(size_t count, size_t size) { return mem_resize(NULL, count, size); }
void *mem_zero(size_t count, size_t size);
void mem_free(void *ptr);
void mem_dense(void *ptr);  // hint for a large allocation written sequentially
size_t mem_used(void);
// For the samples of a page, which are not part of the budget.
Byte *mem_picture(size_t bytes);
void mem_picture_free(Byte *data);
// The document as mapped, read only. Parts of it which are not needed for
// now can leave memory, and come back from the file when they are read.
// The file stays open as long as it is mapped.
void mem_mapped(Bytes file, int fd);
void mem_past(const Byte *p, size_t len);

typedef struct Block Block;
typedef struct {
    Block *head;
    size_t held;
} Arena;  // bytes in its blocks
void *take(Arena *a, size_t count, size_t size);
bool attach(Arena *a, void *ptr, void (*drop)(void *));  // to be dropped with the arena
static inline bool adopt(Arena *a, void *ptr) { return attach(a, ptr, mem_free); }  // a block from mem_new
bool owns(const Arena *a, const void *ptr);  // is this in one of its blocks?
void reset(Arena *a);

typedef struct {
    Byte *data;
    size_t len, cap;
} Buffer;
bool reserve(Buffer *b, size_t need, size_t limit);
bool append(Buffer *b, const void *data, size_t len, size_t limit);
static inline Bytes bytes(const Buffer *b) { return (Bytes){b->data, b->len}; }
static inline void discard(Buffer *b)
{
    mem_free(b->data);
    *b = (Buffer){0};
}
