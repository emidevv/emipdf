// SPDX-License-Identifier: AGPL-3.0-or-later
#if defined(__linux__)
#define _GNU_SOURCE
#elif defined(__APPLE__)
#define _DARWIN_C_SOURCE
#endif
#include "memory.h"
#include "pool.h"
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <stdatomic.h>

#define CHECK(x)                                                    \
    do {                                                            \
        if (!(x)) {                                                 \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); \
            return 1;                                               \
        }                                                           \
    } while (0)
typedef struct {
    int slots, stop;
    _Atomic int done[1024];
} Test;
static bool exercise(void *arg, int index, int slot)
{
    Test *t = arg;
    if (slot < 0 || slot >= t->slots || index == t->stop) return false;
    static _Thread_local bool verified;
    if (slot && !verified) {
#if defined(__linux__)
        pthread_attr_t attr;
        size_t bytes;
        if (pthread_getattr_np(pthread_self(), &attr)) return false;
        int rc = pthread_attr_getstacksize(&attr, &bytes);
        pthread_attr_destroy(&attr);
        if (rc || bytes < (2u << 20)) return false;
#elif defined(__APPLE__)
        if (pthread_get_stacksize_np(pthread_self()) < (2u << 20)) return false;
#endif
        verified = true;
    }
    atomic_fetch_add(t->done + index, 1);
    return true;
}

int main(void)
{
    Budget limited = {.limit = 256}, other = {.limit = 128};
    Byte *p = budget_resize(&limited, NULL, 64);
    CHECK(p && !((uintptr_t)p % _Alignof(max_align_t)));
    p[23] = 123;
    size_t initial = limited.used;
    CHECK(initial > 64 && initial < limited.limit && !other.used && !mem_used());
    CHECK(!budget_resize(&limited, p, SIZE_MAX) && !budget_resize(&limited, p, 256));
    CHECK(p[23] == 123 && limited.used == initial);
    p = budget_resize(&limited, p, 128);
    CHECK(p && limited.used == initial + 64 && p[23] == 123);
    p = budget_resize(&limited, p, 32);
    CHECK(p && limited.used == initial - 32 && p[23] == 123);
    Byte *q = budget_resize(&other, NULL, 32);
    CHECK(q && other.used == limited.used && !mem_used());
    CHECK(!budget_resize(&limited, NULL, 0) && !budget_resize(&limited, p, 0) && !limited.used);
    CHECK(other.used && !budget_resize(&other, q, 0) && !other.used);
    Arena a = {0};
    unsigned char *v = take(&a, 32768, 3);
    CHECK(v && !take(&a, SIZE_MAX, 8) && !mem_new(SIZE_MAX, 1));
    memset(v, 42, 98304);
    CHECK(take(&a, 65536, 1) && v[98303] == 42);
    reset(&a);
    CHECK(mem_used() == 0);
    Buffer b = {0};
    CHECK(append(&b, "abc", 3, 3) && !append(&b, "x", 1, 3));
    CHECK(b.len == 3 && memcmp(b.data, "abc", 3) == 0);
    discard(&b);
    Pool *pool = pool_create();
    CHECK(pool);
    Test t = {.slots = pool_threads(pool), .stop = -1};
    for (int i = 0; i < 128; ++i) CHECK(parallel(pool, 1024, exercise, &t));
    for (int i = 0; i < 1024; ++i) CHECK(t.done[i] == 128);
    if (t.slots > 1) {
        Ticket ticket[1024];
        for (int j = 0; j < 20; ++j) {
            CHECK(begin_stream(pool) && !begin_stream(pool));
            for (int i = 0; i < 1024; ++i) submit(pool, ticket + i, exercise, &t, i, (i % 7) == 0);
            for (int i = 1023; i >= 0; i -= 3) {
                CHECK(receive_ticket(pool, ticket + i));
                CHECK(ready(pool, ticket + i));
            }
            CHECK(finish_stream(pool));
            for (int i = 0; i < 1024; ++i) CHECK(t.done[i] == 129 + j);
            t.stop = 640;
            CHECK(begin_stream(pool));
            submit(pool, ticket, exercise, &t, 640, true);
            CHECK(!receive_ticket(pool, ticket) && !finish_stream(pool));
            // A brief one is there although a job failed, and is opened again after a round.
            Test brief = {.slots = t.slots, .stop = 640};
            CHECK(begin_brief(pool));
            submit(pool, ticket, exercise, &brief, 640, true);
            CHECK(!receive_ticket(pool, ticket) && parallel(pool, 2, exercise, &brief));
            submit(pool, ticket, exercise, &brief, 640, true);
            CHECK(pause_stream(pool) == BRIEF_STREAM && ready(pool, ticket) && pause_stream(pool) == NO_STREAM);
            // One of long tickets waits for nobody but the owner, who can pause it.
            CHECK(begin_stream(pool));
            submit(pool, ticket, exercise, &brief, 1, true);
            CHECK(pause_stream(pool) == LONG_STREAM && ready(pool, ticket) && parallel(pool, 2, exercise, &brief));
            resume_stream(pool, LONG_STREAM);
            submit(pool, ticket, exercise, &brief, 1, true);
            CHECK(!begin_stream(pool) && finish_stream(pool) && ready(pool, ticket));
            t.stop = -1;
        }
    }
    t.stop = 16;
    CHECK(!parallel(pool, 1024, exercise, &t));
    pool_drop(pool);
    CHECK(!mem_used());
    printf("Core checks passed with %d threads\n", t.slots);
    return 0;
}
