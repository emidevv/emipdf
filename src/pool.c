// SPDX-License-Identifier: AGPL-3.0-or-later
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
// Darwin hides the online-processor sysconf selector in strict POSIX mode.
#define _DARWIN_C_SOURCE
#endif
#ifdef __linux__
#define _GNU_SOURCE
#include <sched.h>
#endif
#include "pool.h"
#include "memory.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

#define MAX_THREADS 32
// Waking a thread that sleeps takes 20 to 50 microseconds, longer than many
// jobs on a page. Whoever has nothing to do looks about for a moment first.
// A round is long when it is worth the while of the slow cores: in a short one
// all others would wait for their last job.
enum { PATIENCE = 40000, LONG = 300000, LINE = 128 };  // nanoseconds, bytes
enum { FAST, SLOW };

typedef struct {
    Pool *pool;
    int slot;
    pthread_t id;
} Worker;
struct Pool {
    // The number of the round, whether it takes helpers, also those on slow
    // cores, and how many it has. All in one word: nobody joins a round that
    // is over. The gaps keep what changes often away from the rest.
    _Atomic uint64_t gate;
    char gap[LINE];
    _Atomic int cursor;
    char gap2[LINE];
    Job job;
    void *ctx;
    int tasks;
    bool stream, busy;
    _Atomic bool failed, stop, drained, owner_sleeps;
    _Atomic int sleepers[2], queued;
    int total, made, crew[2];
    bool brief, quiet;
    uint64_t round;
    pthread_mutex_t lock;
    pthread_cond_t begin[2], work, done;
    int idle;
    Ticket *head[2], *tail[2];
    pthread_t owner;
    double begun[3];  // the clocks when the page began
    double patience;  // with it, in seconds
    Keepsake kept[KEEPSAKES];
    Worker w[MAX_THREADS - 1];
};
#define HELPERS UINT64_C(0xffff)
#define OPEN UINT64_C(0x10000)
#define ALL UINT64_C(0x20000)
#define ROUND 18

Keepsake *pool_keepsake(Pool *p, Keeping what)
{ return p && pthread_equal(p->owner, pthread_self()) ? p->kept + what : NULL; }

static int64_t clock_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static inline void breathe(void)
{
#if defined(__aarch64__)
    for (int i = 0; i < 8; ++i) __asm__ volatile("isb");
#elif defined(__x86_64__)
    for (int i = 0; i < 4; ++i) __builtin_ia32_pause();
#endif
}

// Looks for a moment whether something comes true.
#define WATCH(what)                                                         \
    for (int64_t end = clock_ns() + PATIENCE; !(what) && clock_ns() < end;) \
        for (int i = 0; i < 8 && !(what); ++i) breathe()

// Calls helpers of one kind. Those who are awake come by themselves.
static void rouse(Pool *p, int kind, int n)
{
    int asleep = atomic_load(p->sleepers + kind);
    n -= p->crew[kind] - asleep;
    if (!asleep || n <= 0) return;
    pthread_mutex_lock(&p->lock);
    if (n >= asleep) pthread_cond_broadcast(p->begin + kind);
    else
        while (n-- > 0) pthread_cond_signal(p->begin + kind);
    pthread_mutex_unlock(&p->lock);
}

static void help(Pool *p, int slot)
{
    int64_t late = !slot && p->crew[SLOW] ? clock_ns() + LONG : 0;
    while (!atomic_load_explicit(&p->failed, memory_order_relaxed)) {
        int i = atomic_fetch_add_explicit(&p->cursor, 1, memory_order_relaxed);
        if (i >= p->tasks) break;
        if (!p->job(p->ctx, i, slot) || mem_page_over()) atomic_store_explicit(&p->failed, true, memory_order_relaxed);
        if (late && p->tasks - i > p->total && clock_ns() > late) {
            late = 0;
            atomic_fetch_or(&p->gate, ALL);
            rouse(p, SLOW, p->crew[SLOW]);
        }
    }
}

// Pop under the lock, execute outside it, and publish completion under
// the lock. Jobs share only immutable inputs and separate output storage.
static bool assist(Pool *p, int slot)
{
    int q = p->head[1] != NULL;
    Ticket *t = p->head[q];
    if (!t) return false;
    p->head[q] = t->next;
    if (!p->head[q]) p->tail[q] = NULL;
    atomic_fetch_sub(&p->queued, 1);
    pthread_mutex_unlock(&p->lock);
    bool ok = t->job(t->ctx, t->index, slot);
    if (!ok) atomic_store_explicit(&p->failed, true, memory_order_relaxed);
    pthread_mutex_lock(&p->lock);
    t->valid = ok;
    atomic_store(&t->done, true);
    if (atomic_load(&p->owner_sleeps)) pthread_cond_signal(&p->done);
    return true;
}

static void attend(Pool *p, int slot)
{
    pthread_mutex_lock(&p->lock);
    for (;;) {
        if (assist(p, slot)) continue;
        if (atomic_load(&p->drained)) break;
        pthread_mutex_unlock(&p->lock);
        WATCH(atomic_load(&p->queued) || atomic_load(&p->drained));
        pthread_mutex_lock(&p->lock);
        if (p->head[0] || p->head[1] || atomic_load(&p->drained)) continue;
        ++p->idle;
        pthread_cond_wait(&p->work, &p->lock);
        --p->idle;
    }
    pthread_mutex_unlock(&p->lock);
}

// Whether this helper may join, and has not been in this round before.
static bool open_to(uint64_t gate, int kind, uint64_t seen)
{ return (gate & OPEN) && gate >> ROUND != seen && (kind == FAST || (gate & ALL)); }

static void *worker_main(void *arg)
{
    Worker *w = arg;
    Pool *p = w->pool;
    const int kind = w->slot > p->crew[FAST] ? SLOW : FAST;
    uint64_t seen = 0, g;
    for (;;) {
        WATCH(open_to(atomic_load(&p->gate), kind, seen) || atomic_load(&p->stop));
        g = atomic_load(&p->gate);
        if (!open_to(g, kind, seen)) {
            pthread_mutex_lock(&p->lock);
            atomic_fetch_add(p->sleepers + kind, 1);
            while (g = atomic_load(&p->gate), !open_to(g, kind, seen) && !atomic_load(&p->stop))
                pthread_cond_wait(p->begin + kind, &p->lock);
            atomic_fetch_sub(p->sleepers + kind, 1);
            pthread_mutex_unlock(&p->lock);
        }
        if (atomic_load(&p->stop)) return NULL;
        // Who comes after the others have done the work has nothing to do, and
        // nobody waits for them.
        while (open_to(g, kind, seen) && !atomic_compare_exchange_weak(&p->gate, &g, g + 1)) {}
        if (!open_to(g, kind, seen)) continue;
        seen = g >> ROUND;
        if (p->stream) attend(p, w->slot);
        else help(p, w->slot);
        g = atomic_fetch_sub(&p->gate, 1);
        if (!(g & OPEN) && (g & HELPERS) == 1 && atomic_load(&p->owner_sleeps)) {
            pthread_mutex_lock(&p->lock);
            pthread_cond_signal(&p->done);
            pthread_mutex_unlock(&p->lock);
        }
    }
}

static void open_gate(Pool *p, int helpers, bool all)
{
    atomic_store(&p->failed, false);
    atomic_store(&p->gate, ++p->round << ROUND | OPEN | (all ? ALL : 0));
    if (helpers) rouse(p, FAST, helpers);
    if (all) rouse(p, SLOW, p->crew[SLOW]);
}

// Lets nobody in any more and waits for those who are at their last job.
static void close_gate(Pool *p)
{
    if (!(atomic_fetch_and(&p->gate, ~OPEN) & HELPERS)) return;
    WATCH(!(atomic_load(&p->gate) & HELPERS));
    if (!(atomic_load(&p->gate) & HELPERS)) return;
    pthread_mutex_lock(&p->lock);
    atomic_store(&p->owner_sleeps, true);
    while (atomic_load(&p->gate) & HELPERS) pthread_cond_wait(&p->done, &p->lock);
    atomic_store(&p->owner_sleeps, false);
    pthread_mutex_unlock(&p->lock);
}

static bool start(Worker *w, void *(*work)(void *))
{
    // Darwin's default worker stack is only 512 KiB. Keep bounded recursive
    // geometry on a known stack, or use the caller alone.
    pthread_attr_t attr;
    if (pthread_attr_init(&attr)) return false;
    bool ok = !pthread_attr_setstacksize(&attr, (size_t)2 << 20) && !pthread_create(&w->id, &attr, work, w);
    pthread_attr_destroy(&attr);
    return ok;
}

// The first helper brings the others, so that the owner can begin.
static void *first_main(void *arg)
{
    Worker *w = arg;
    Pool *p = w->pool;
    while (p->made < p->total - 1 && !atomic_load(&p->stop) && start(p->w + p->made, worker_main)) ++p->made;
    return worker_main(arg);
}

static int processors(int *fast)
{
    long n = sysconf(_SC_NPROCESSORS_ONLN);
#ifdef __linux__
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof set, &set) == 0) n = CPU_COUNT(&set);
#endif
    if (n < 1) n = 1;
    if (n > MAX_THREADS) n = MAX_THREADS;
    *fast = (int)n;
#ifdef __APPLE__
    int quick = 0;
    size_t size = sizeof quick;
    if (!sysctlbyname("hw.perflevel0.logicalcpu", &quick, &size, NULL, 0) && quick > 0 && quick < n) *fast = quick;
#endif
    return (int)n;
}

Pool *pool_create(void)
{
    Pool *p = mem_zero(1, sizeof *p);
    if (!p) return NULL;
    pthread_cond_t *wait[] = {p->begin, p->begin + 1, &p->work, &p->done};
    int n = 0;
    bool ok = !pthread_mutex_init(&p->lock, NULL);
    while (ok && n < 4 && !pthread_cond_init(wait[n], NULL)) ++n;
    if (!ok || n < 4) {
        while (n--) pthread_cond_destroy(wait[n]);
        if (ok) pthread_mutex_destroy(&p->lock);
        mem_free(p);
        return NULL;
    }
    int fast;
    p->owner = pthread_self();
    p->total = processors(&fast);
    p->crew[FAST] = fast - 1;
    p->crew[SLOW] = p->total - fast;
    for (int i = 1; i < p->total; ++i) p->w[i - 1] = (Worker){.pool = p, .slot = i};
    p->made = 1;
    if (p->total > 1 && !start(p->w, first_main)) p->total = 1;
    return p;
}

int pool_threads(const Pool *p) { return p ? p->total : 1; }

bool parallel(Pool *p, int count, Job job, void *ctx)
{
    if (count < 0 || count > 1000000000) return false;
    if (count > 1 && p && !p->quiet && pthread_equal(p->owner, pthread_self()) && p->brief) {
        const Streaming kind = pause_stream(p);
        const bool ok = parallel(p, count, job, ctx);
        resume_stream(p, kind);
        return ok;
    }
    if (!p || p->total == 1 || count <= 1 || p->stream || p->busy || p->quiet) {
        for (int i = 0; i < count; ++i)
            if (!job(ctx, i, 0) || mem_page_over()) return false;
        return true;
    }
    p->busy = true;  // what a job asks for in its turn it does itself
    p->job = job;
    p->ctx = ctx;
    p->tasks = count;
    atomic_store(&p->cursor, 0);
    open_gate(p, count - 1, false);
    help(p, 0);
    close_gate(p);
    p->busy = false;
    return !atomic_load(&p->failed);
}

// Processor time does not depend on what else the machine is doing, but the owner can also wait for the
// others to do the work.
static double spent(const Pool *p, int i)
{
    static const clockid_t clocks[] = {CLOCK_MONOTONIC, CLOCK_THREAD_CPUTIME_ID, CLOCK_PROCESS_CPUTIME_ID};
    struct timespec t;
    return clock_gettime(clocks[i], &t) ? 0 : t.tv_sec + t.tv_nsec * 1e-9 - p->begun[i];
}

void pool_begin_page(Pool *p)
{
    for (int i = 0; p && i < 3; ++i) p->begun[i] = 0, p->begun[i] = spent(p, i);
    pool_patience(p, 0);
}

double pool_clock(const Pool *p) { return p ? spent(p, 0) : 0; }
void pool_excuse(Pool *p, double seconds)
{
    if (p) p->begun[0] += seconds;
}

void pool_patience(Pool *p, double seconds)
{
    if (p) p->patience = seconds;
}

bool pool_weary(const Pool *p)
{
    if (!p || !pthread_equal(p->owner, pthread_self())) return false;
    const double t = pool_clock(p) - p->patience;
    return mem_page_over() || (t > 5 && (spent(p, 1) > 5 || (t > 8 && spent(p, 2) > 8)));
}

bool pool_mine(const Pool *p) { return p && pthread_equal(p->owner, pthread_self()) && !p->busy; }

void pool_quiet(Pool *p, bool quiet)
{
    if (p) p->quiet = quiet;
}

static bool open_stream(Pool *p, bool brief)
{
    if (!p || p->stream || p->total == 1) return false;
    p->stream = true;
    p->brief = brief;
    atomic_store(&p->drained, false);
    // For a brief one helpers are called as tickets come.
    open_gate(p, brief ? 0 : p->crew[FAST], !brief);
    return true;
}

bool begin_stream(Pool *p) { return open_stream(p, false); }
bool begin_brief(Pool *p) { return open_stream(p, true); }

Streaming pause_stream(Pool *p)
{
    if (!p || !p->stream) return NO_STREAM;
    const Streaming kind = p->brief ? BRIEF_STREAM : LONG_STREAM;
    (void)finish_stream(p);  // which job failed is known to its ticket
    return kind;
}

void resume_stream(Pool *p, Streaming kind)
{
    if (kind) (void)open_stream(p, kind == BRIEF_STREAM);
}

void submit(Pool *p, Ticket *t, Job job, void *ctx, int index, bool urgent)
{
    *t = (Ticket){.job = job, .ctx = ctx, .index = index};
    pthread_mutex_lock(&p->lock);
    if (p->tail[urgent]) p->tail[urgent]->next = t;
    else p->head[urgent] = t;
    p->tail[urgent] = t;
    if (atomic_fetch_add(&p->queued, 1) < p->idle) pthread_cond_signal(&p->work);
    else if (atomic_load(p->sleepers + FAST)) pthread_cond_signal(p->begin + FAST);
    pthread_mutex_unlock(&p->lock);
}

bool ready(Pool *p, Ticket *t)
{
    (void)p;
    return atomic_load(&t->done);
}

bool receive_ticket(Pool *p, Ticket *t)
{
    pthread_mutex_lock(&p->lock);
    while (!atomic_load(&t->done) && assist(p, 0)) {}
    pthread_mutex_unlock(&p->lock);
    WATCH(atomic_load(&t->done));
    if (!atomic_load(&t->done)) {
        pthread_mutex_lock(&p->lock);
        atomic_store(&p->owner_sleeps, true);
        while (!atomic_load(&t->done))
            if (!assist(p, 0)) pthread_cond_wait(&p->done, &p->lock);
        atomic_store(&p->owner_sleeps, false);
        pthread_mutex_unlock(&p->lock);
    }
    return t->valid;
}

typedef struct {
    Job job;
    void *ctx;
    int count;
    _Atomic int next;
    _Atomic bool failed;
} Gathering;

static bool take_turns(void *arg, int index, int slot)
{
    Gathering *g = arg;
    (void)index;
    for (int i; !atomic_load(&g->failed) && (i = atomic_fetch_add(&g->next, 1)) < g->count;)
        if (!g->job(g->ctx, i, slot) || mem_page_over()) atomic_store(&g->failed, true);
    return true;
}

bool together(Pool *p, int count, Job job, void *ctx)
{
    if (!p || !p->stream || p->quiet || count < 2 || !pool_mine(p)) return parallel(p, count, job, ctx);
    Gathering g = {.job = job, .ctx = ctx, .count = count};
    Ticket ticket[MAX_THREADS];
    const int helpers = p->total - 1 < count - 1 ? p->total - 1 : count - 1;
    for (int i = 0; i < helpers; ++i) submit(p, ticket + i, take_turns, &g, i, true);
    take_turns(&g, 0, 0);
    for (int i = 0; i < helpers; ++i) receive_ticket(p, ticket + i);
    return !atomic_load(&g.failed);
}

bool finish_stream(Pool *p)
{
    if (!p || !p->stream) return false;
    pthread_mutex_lock(&p->lock);
    atomic_store(&p->drained, true);
    if (p->idle) pthread_cond_broadcast(&p->work);
    while (assist(p, 0)) {}
    pthread_mutex_unlock(&p->lock);
    close_gate(p);
    p->stream = p->brief = false;
    return !atomic_load(&p->failed);
}

void pool_drop(Pool *p)
{
    if (!p) return;
    pthread_mutex_lock(&p->lock);
    atomic_store(&p->stop, true);
    pthread_cond_broadcast(p->begin + FAST);
    pthread_cond_broadcast(p->begin + SLOW);
    pthread_mutex_unlock(&p->lock);
    // The first one knows how many there are.
    if (p->total > 1) pthread_join(p->w[0].id, NULL);
    for (int i = 1; p->total > 1 && i < p->made; ++i) pthread_join(p->w[i].id, NULL);
    pthread_cond_destroy(&p->done);
    pthread_cond_destroy(&p->work);
    pthread_cond_destroy(p->begin + SLOW);
    pthread_cond_destroy(p->begin + FAST);
    pthread_mutex_destroy(&p->lock);
    for (int i = 0; i < KEEPSAKES; ++i)
        if (p->kept[i].data) p->kept[i].drop(p->kept[i].data);
    mem_free(p);
}
