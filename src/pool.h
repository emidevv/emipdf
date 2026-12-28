// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include <stdatomic.h>
#include <stdbool.h>

// One owner dispatches independent tasks. Calls are synchronous. Each worker
// gets a stable slot (0 is the calling thread) for per-thread scratch.
typedef struct Pool Pool;
typedef bool (*Job)(void *ctx, int task, int slot);
Pool *pool_create(void);
int pool_threads(const Pool *pool);
bool parallel(Pool *pool, int count, Job job, void *ctx);
// Whether this thread may call the others: it is the owner, and in no job.
bool pool_mine(const Pool *pool);
// Our painters are quick with what they were made for, and can be slower than the library by any factor with a
// hundred thousand marks of another kind. Whoever works for long asks now and then whether that is too long for
// the page, and gives up. Only the owner is told.
void pool_begin_page(Pool *pool);
bool pool_weary(const Pool *pool);
// The seconds since the page began, some of them that say nothing about our painters, and some more for a page that
// takes the library long, too.
double pool_clock(const Pool *pool);
void pool_excuse(Pool *pool, double seconds);
void pool_patience(Pool *pool, double seconds);
// Leave the other threads asleep for jobs that are smaller than their waking.
void pool_quiet(Pool *pool, bool quiet);
void pool_drop(Pool *pool);

// What the owner keeps of one job for the next. The pool drops it in the end.
// Another thread gets NULL.
typedef enum { KEEP_CELL, KEEP_PICTURE, KEEP_LARGE, KEEP_JBIG2, KEEP_PAINT, KEEP_ALBUM, KEEP_CURVES, KEEPSAKES } Keeping;
typedef struct {
    void *data;
    void (*drop)(void *data);
} Keepsake;
Keepsake *pool_keepsake(Pool *pool, Keeping what);

// During a streaming phase the owner may enqueue independent work and
// consume results in order. Tickets and inputs must remain live through
// finish_stream. Only the owner calls these functions. Workers never wait
// on other workers. A synchronous parallel call during a stream runs inline.
typedef struct Ticket {
    struct Ticket *next;
    Job job;
    void *ctx;
    int index;
    _Atomic bool done;
    bool valid;
} Ticket;
bool begin_stream(Pool *pool);
// The tickets of a brief stream are short. A synchronous parallel call by the owner waits for
// them, has all threads to itself, and opens the stream again. So can the owner by hand, with
// a stream of either kind: pause_stream says which one there was.
typedef enum { NO_STREAM, LONG_STREAM, BRIEF_STREAM } Streaming;
bool begin_brief(Pool *pool);
Streaming pause_stream(Pool *pool);
void resume_stream(Pool *pool, Streaming kind);
// The same as parallel, but during a stream the other threads help as soon as they can.
bool together(Pool *pool, int count, Job job, void *ctx);
void submit(Pool *pool, Ticket *ticket, Job job, void *ctx, int index, bool urgent);
bool ready(Pool *pool, Ticket *ticket);
bool receive_ticket(Pool *pool, Ticket *ticket);
bool finish_stream(Pool *pool);
