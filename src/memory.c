// SPDX-License-Identifier: AGPL-3.0-or-later
#if defined(__linux__) || defined(__APPLE__)
#define _DEFAULT_SOURCE
#define _DARWIN_C_SOURCE
#include <sys/mman.h>
#include <unistd.h>
#endif
#ifdef __APPLE__
#include <mach/vm_statistics.h>
#endif
#include "memory.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>
#include <sys/resource.h>

// Everything that is taken here, by the library as well, has to fit into this.
// With the code, the stacks, the picture and the parts of the file in memory
// the program then stays below 2 GB, whatever a file asks for. The largest
// pages known need 0.7 GB.
#define MAX_BYTES ((size_t)1792 << 20)
static Budget native = {.limit = MAX_BYTES};
// Vectors of 16 bytes live in these blocks. max_align_t is not enough for
// them everywhere: on Apple's ARM it is 8, though malloc() gives 16.
#define ALIGNMENT 16
typedef struct {
    _Alignas(ALIGNMENT) size_t size;
    size_t room;
} Allocation;  // room: of a large block, else 0

// What malloc() takes for a block: 8 bytes more, in steps of 16. A block of
// 16 bytes is three times as large as it looks, and a file can ask for
// millions of them.
static size_t taken(size_t total) { return (total + sizeof(size_t) + ALIGNMENT - 1) & ~(size_t)(ALIGNMENT - 1); }

// ---- Large blocks ----
// New memory comes page by page when it is touched first. On macOS the threads that touch
// pages of one mapping wait for each other there: with eight of them a large picture takes
// longer to get its pages than to be painted. So a large block is a row of small mappings.
// Neighbours have different tags, or the system would join them. Blocks that are given back
// are kept with their pages for the next ones of about their size.
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define EMIPDF_NO_LARGE_BLOCKS
#endif
#endif
#if defined(__APPLE__) && !defined(EMIPDF_NO_LARGE_BLOCKS)
enum { LARGE = 1 << 20, PIECE = 1 << 18, UNIT = 1 << 14, KEPT = 16, KEPT_BYTES = 128 << 20 };
static struct {
    Allocation *at[KEPT];
    int n;
    _Atomic size_t bytes;
    pthread_mutex_t lock;
} kept = {.lock = PTHREAD_MUTEX_INITIALIZER};
static bool is_large(size_t total) { return total >= LARGE; }

static Allocation *map_pieces(size_t bytes)
{
    enum { FIRST = VM_MEMORY_APPLICATION_SPECIFIC_1 };
    const int tag = (int)VM_MAKE_TAG((unsigned)FIRST), other = (int)VM_MAKE_TAG(FIRST + 1u);
    Byte *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, tag, 0);
    if (p == MAP_FAILED) return NULL;
    for (size_t at = PIECE; at < bytes; at += 2 * PIECE) {
        const size_t n = bytes - at < PIECE ? bytes - at : PIECE;
        if (mmap(p + at, n, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE | MAP_FIXED, other, 0) == MAP_FAILED) {
            munmap(p, bytes);
            return NULL;
        }
    }
    return (Allocation *)(void *)p;
}

static Allocation *kept_take(int i)
{
    Allocation *a = kept.at[i];
    kept.bytes -= a->room;
    memmove(kept.at + i, kept.at + i + 1, (size_t)(--kept.n - i) * sizeof *kept.at);
    return a;
}

static Allocation *large_new(size_t total, bool fresh)
{
    const size_t need = (total + UNIT - 1) & ~(size_t)(UNIT - 1);
    int best = -1;
    pthread_mutex_lock(&kept.lock);
    for (int i = 0; !fresh && i < kept.n; ++i) {
        const size_t room = kept.at[i]->room;
        if (room >= need && room / 2 <= need && (best < 0 || room < kept.at[best]->room)) best = i;
    }
    Allocation *a = best < 0 ? NULL : kept_take(best);
    pthread_mutex_unlock(&kept.lock);
    if (a) return a;
    a = map_pieces(need);
    if (a) a->room = need;
    return a;
}

// Keeps this one, or none at all, and lets the oldest go if they are too many.
static void large_drop(Allocation *a)
{
    Allocation *gone[KEPT + 1];
    int n = 0;
    const size_t room = a ? a->room : KEPT_BYTES;
    pthread_mutex_lock(&kept.lock);
    while (kept.n && (kept.n == KEPT || kept.bytes + room > KEPT_BYTES)) gone[n++] = kept_take(0);
    if (a && room <= KEPT_BYTES) {
        kept.at[kept.n++] = a;
        kept.bytes += room;
    } else if (a) gone[n++] = a;
    pthread_mutex_unlock(&kept.lock);
    while (n--) munmap(gone[n], gone[n]->room);
}

// They are not in the budget. If much of it is taken they have to go.
static void large_check(size_t used)
{
    if (used > MAX_BYTES / 2 && kept.bytes) large_drop(NULL);
}
#else
static bool is_large(size_t total)
{
    (void)total;
    return false;
}
static Allocation *large_new(size_t total, bool fresh)
{
    (void)total;
    (void)fresh;
    return NULL;
}
static void large_drop(Allocation *a) { (void)a; }
static void large_check(size_t used) { (void)used; }
#endif

static void release(Allocation *a)
{
    if (a && a->room) large_drop(a);
    else free(a);
}

// realloc() for both kinds, or a new block that is empty.
static Allocation *changed(Allocation *a, size_t total, bool fresh)
{
    const bool large = is_large(total);
    Allocation *b;
    if (!large && !(a && a->room)) {
        // calloc() knows which pages are new and thus empty. Those that nobody writes to cost nothing.
        b = fresh ? calloc(1, total) : realloc(a, total);
        if (b) b->room = 0;
        return b;
    }
    if (a && a->room >= total && a->room / 2 <= total) return a;
    b = large ? large_new(total, fresh) : malloc(total);
    if (!b) return NULL;
    if (!large) b->room = 0;
    if (a) memcpy(b + 1, a + 1, (a->size < total ? a->size : total) - sizeof *a);
    release(a);
    return b;
}

Budget *mem_budget(void) { return &native; }
size_t mem_used(void) { return atomic_load_explicit(&native.used, memory_order_relaxed); }

static atomic_bool over;
static int *_Atomic told;
bool mem_page_over(void) { return atomic_load_explicit(&over, memory_order_relaxed); }
void mem_next_page(void) { atomic_store(&over, false); }

static _Thread_local uintptr_t stack_end;  // as far as it may be used
bool mem_stack_over(void) { return (uintptr_t)__builtin_frame_address(0) < stack_end; }
void mem_stack_begins(void)
{
    enum { USUAL = 8 << 20 };
    struct rlimit r;
    const size_t room = getrlimit(RLIMIT_STACK, &r) || r.rlim_cur > USUAL ? USUAL : (size_t)r.rlim_cur;
    stack_end = (uintptr_t)__builtin_frame_address(0) - room / 4 * 3;
}

static void tell(void)
{
    int *const flag = atomic_load(&told);
    if (flag) *flag = 1;
}

void mem_end_page(void)
{
    atomic_store(&over, true);
    tell();
}

void mem_tell(int *flag)
{
    atomic_store(&told, flag);
    if (mem_page_over()) tell();
}

static bool charge(Budget *owner, size_t bytes, size_t limit)
{
    size_t before = atomic_load_explicit(&owner->used, memory_order_relaxed);
    if (before <= limit && bytes <= limit - before) {
        // Adds first. Comparing first takes much longer when several threads do it at the same moment.
        before = atomic_fetch_add_explicit(&owner->used, bytes, memory_order_relaxed);
        if (before <= limit && bytes <= limit - before) return true;
        atomic_fetch_sub_explicit(&owner->used, bytes, memory_order_relaxed);
    }
    atomic_store(&owner->refused, true);
    return false;
}

static void *resize(Budget *owner, void *ptr, size_t bytes, size_t limit, bool fresh)
{
    if (bytes > SIZE_MAX - 4 * sizeof(Allocation)) return NULL;
    Allocation *base = ptr ? (Allocation *)ptr - 1 : NULL;
    size_t prior = base ? taken(base->size) : 0;
    if (!bytes) {
        if (base) {
            release(base);
            atomic_fetch_sub_explicit(&owner->used, prior, memory_order_relaxed);
        }
        return NULL;
    }
    size_t total = bytes + sizeof(Allocation), now = taken(total);
    size_t extra = now > prior ? now - prior : 0;
    if (extra && !charge(owner, extra, limit)) return NULL;
    if (extra) large_check(mem_used());
    Allocation *result = changed(base, total, fresh);
    if (!result) {
        if (extra) atomic_fetch_sub_explicit(&owner->used, extra, memory_order_relaxed);
        atomic_store(&owner->refused, true);
        return NULL;
    }
    result->size = total;
    if (prior > now) atomic_fetch_sub_explicit(&owner->used, prior - now, memory_order_relaxed);
    return result + 1;
}

void *budget_resize(Budget *owner, void *ptr, size_t bytes)
{
    if (!owner) owner = &native;
    return resize(owner, ptr, bytes, owner == &native && mem_page_over() ? 0 : owner->limit, false);
}

// The library takes it well if a large block is refused, but some of its parts
// (the colour conversion, for one) crash without a small one. Those may take a
// little more than the limit, and the program ends if that is not enough.
enum { SMALL_BLOCK = 4 << 20, RESERVE = 128 << 20 };
static void (*last_words)(void);
void mem_at_end(void (*f)(void)) { last_words = f; }

void *mem_library(void *ptr, size_t bytes)
{
    void *p = budget_resize(NULL, ptr, bytes);
    if (p || !bytes || bytes > SMALL_BLOCK) return p;
    tell();
    p = resize(&native, ptr, bytes, MAX_BYTES + RESERVE, false);
    if (!p && last_words) last_words();
    return p;
}

static Budget pictures = {.limit = SIZE_MAX / 2};
Byte *mem_picture(size_t bytes) { return resize(&pictures, NULL, bytes, pictures.limit, false); }
void mem_picture_free(Byte *data) { (void)resize(&pictures, data, 0, pictures.limit, false); }

void mem_free(void *ptr) { (void)budget_resize(NULL, ptr, 0); }

void *mem_resize(void *ptr, size_t count, size_t size)
{
    if (!size || !count || count > MAX_BYTES / size) return NULL;
    return budget_resize(NULL, ptr, count * size);
}

// Only complete pages strictly inside this live allocation qualify.
// This is an optional kernel hint. No alignment or page size is assumed.
void mem_dense(void *ptr)
{
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    Allocation *p = (Allocation *)ptr - 1;
    if (p->size < (4u << 20)) return;
    long page = sysconf(_SC_PAGESIZE);
    if (page <= 0 || (page & (page - 1))) return;
    uintptr_t mask = (uintptr_t)page - 1;
    uintptr_t lo = ((uintptr_t)ptr + mask) & ~mask;
    uintptr_t hi = ((uintptr_t)p + p->size) & ~mask;
    if (hi > lo) (void)madvise((void *)lo, hi - lo, MADV_HUGEPAGE);
#else
    (void)ptr;
#endif
}

static Bytes mapped;
static int mapped_fd = -1;

void mem_mapped(Bytes file, int fd)
{
    mapped = file;
    mapped_fd = fd;
}

void mem_past(const Byte *p, size_t len)
{
#if defined(__linux__) || defined(__APPLE__)
    // Only pages of the read-only mapping come back with their contents.
    if (!mapped.len || p < mapped.data || len > mapped.len || (size_t)(p - mapped.data) > mapped.len - len) return;
    long page = sysconf(_SC_PAGESIZE);
    if (page <= 0 || (page & (page - 1))) return;
    uintptr_t mask = (uintptr_t)page - 1, lo = ((uintptr_t)p + mask) & ~mask, hi = ((uintptr_t)p + len) & ~mask;
    if (hi <= lo) return;
#ifdef __APPLE__
    // madvise() is a mere hint there, and the pages stay in the process.
    // The same part of the file, mapped once more in the same place, takes
    // them out; the kernel swaps the two in one step, so that others may
    // go on reading. Each call interrupts all cores: not for small parts.
    if (hi - lo < (256u << 10) || mapped_fd < 0) return;
    (void)mmap((void *)lo, hi - lo, PROT_READ, MAP_PRIVATE | MAP_FIXED, mapped_fd,
               (off_t)(lo - (uintptr_t)mapped.data));
#else
    (void)madvise((void *)lo, hi - lo, MADV_DONTNEED);
#endif
#else
    (void)p;
    (void)len;
#endif
}

void *mem_zero(size_t count, size_t size)
{
    if (!size || !count || count > MAX_BYTES / size) return NULL;
    return resize(&native, NULL, count * size, mem_page_over() ? 0 : MAX_BYTES, true);
}

struct Block {
    Block *next;
    size_t pos, size;
    void (*drop)(void *);
    void *kept;
    _Alignas(ALIGNMENT) Byte items[];
};

void *take(Arena *a, size_t count, size_t size)
{
    if (!count || !size || count > (MAX_BYTES - 256) / size) return NULL;
    const size_t align = ALIGNMENT;
    size_t n = (count * size + align - 1) & ~(align - 1);
    Block *b = a->head;
    if (!b || b->size - b->pos < n) {
        size_t cap = n < 65536 ? 65536 : n;
        b = mem_new(1, sizeof(Block) + cap);
        if (!b) return NULL;
        b->size = cap;
        b->pos = 0;
        b->drop = NULL;
        b->next = a->head;
        a->head = b;
        a->held += cap;
    }
    void *obj = (Byte *)b->items + b->pos;
    b->pos += n;
    return obj;
}

bool attach(Arena *a, void *ptr, void (*drop)(void *))
{
    Block *b = mem_zero(1, sizeof *b);
    if (!b) return false;
    // Behind the head, which still has room.
    Block **at = a->head ? &a->head->next : &a->head;
    b->kept = ptr;
    b->drop = drop;
    b->next = *at;
    *at = b;
    return true;
}

bool owns(const Arena *a, const void *ptr)
{
    const Block *b = a->head;
    while (b && (uintptr_t)ptr - (uintptr_t)b->items >= b->pos) b = b->next;
    return b;
}

void reset(Arena *a)
{
    while (a->head) {
        Block *b = a->head;
        a->head = b->next;
        if (b->drop) b->drop(b->kept);
        mem_free(b);
    }
    a->held = 0;
}

bool reserve(Buffer *b, size_t need, size_t limit)
{
    if (need > limit) return false;
    if (b->cap >= need) return true;
    size_t cap = b->cap ? b->cap : 4096;
    if (cap > limit) cap = limit;
    while (cap < need) cap = cap > limit / 2 ? limit : cap * 2;
    Byte *p = mem_resize(b->data, cap, 1);
    if (!p) return false;
    b->data = p;
    b->cap = cap;
    return true;
}

bool append(Buffer *b, const void *data, size_t len, size_t limit)
{
    if (len > limit || b->len > limit - len || !reserve(b, b->len + len, limit)) return false;
    if (len) memcpy(b->data + b->len, data, len);
    b->len += len;
    return true;
}
