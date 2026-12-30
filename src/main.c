// SPDX-License-Identifier: AGPL-3.0-or-later
#include "fallback.h"
#include "memory.h"
#include "renderer.h"
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int positive(const char *s)
{
    char *end;
    long n = strtol(s, &end, 10);
    return *end == 0 && n > 0 && n <= INT_MAX ? (int)n : 0;
}

static Bytes map_file(const char *path, int *handle)
{
    int fd = *handle = open(path, O_RDONLY);
    if (fd < 0) return (Bytes){0};
    struct stat st;
    void *p = MAP_FAILED;
    if (!fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size > 0 && st.st_size <= (INT64_C(16) << 30))
        p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) return (Bytes){0};
    return (Bytes){p, (size_t)st.st_size};
}

static bool save_ppm(const Frame *im, const char *prefix, int n)
{
    char path[4096];
    int len = snprintf(path, sizeof path, "%s_p%d.ppm", prefix, n);
    if (len < 0 || (size_t)len >= sizeof path) return false;
    FILE *f = fopen(path, "wb");
    if (!f) return false;
    size_t bytes = (size_t)im->w * im->h * 3;
    bool ok = fprintf(f, "P6\n%d %d\n255\n", im->w, im->h) > 0 && fwrite(im->data, 1, bytes, f) == bytes;
    return fclose(f) == 0 && ok;
}

// Who waits for half a minute takes the program for hung, so give a page up shortly before
// that and say so. Opening the document counts towards the first page: nobody has seen
// anything until then. On a crowded machine a page has not had its time by then. It gets
// some more. A page that does not end by itself soon after that ends the whole program.
// The handler uses only async-signal-safe functions.
#ifndef EMIPDF_TIMEOUT_SECONDS
#define EMIPDF_TIMEOUT_SECONDS 28
#endif
enum { MORE_SECONDS = 10, LAST_SECONDS = 2 };
static char timeout_msg[128], memory_msg[128];
static volatile sig_atomic_t timeout_len, memory_len, waited_more, page;
static struct timespec worked;  // processor time when the page began

static void timed_out(int sig)
{
    (void)sig;
    struct timespec now_worked;
    unsigned more = 0;
    if (!waited_more && !clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &now_worked) &&
        now_worked.tv_sec - worked.tv_sec < EMIPDF_TIMEOUT_SECONDS * 2 / 3) {
        waited_more = 1;
        more = MORE_SECONDS;
    } else if (page && !mem_page_over()) {
        mem_end_page();
        more = LAST_SECONDS;
    }
    if (more) {
        signal(SIGALRM, timed_out);  // it may count for one signal only
        alarm(more);
        return;
    }
    ssize_t r = write(STDOUT_FILENO, timeout_msg, (size_t)timeout_len);
    (void)r;
    _Exit(0);
}

// The library cannot go on, in whatever thread. The first one says so.
static void out_of_memory(void)
{
    static atomic_flag said = ATOMIC_FLAG_INIT;
    while (atomic_flag_test_and_set(&said)) pause();
    ssize_t r = write(STDOUT_FILENO, memory_msg, (size_t)memory_len);
    (void)r;
    _Exit(0);
}

static void start_timer(int n, bool anew)
{
    unsigned left = alarm(0);
    static const char line[] = "{\"paso\":\"%s\",\"n\":%d,\"error\":\"%s limit\"}\n";
    timeout_len = snprintf(timeout_msg, sizeof timeout_msg, line, n ? "pagina" : "abrir", n, "time");
    memory_len = snprintf(memory_msg, sizeof memory_msg, line, n ? "pagina" : "abrir", n, "memory");
    page = n;
    if (anew || !left) {
        waited_more = 0;
        clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &worked);
        left = EMIPDF_TIMEOUT_SECONDS;
    }
    alarm(left);
}

typedef struct {
    Bytes file;
    int count;
    Renderer *native;  // our painters, unless they cannot read the file
    Fallback *mu;      // the library, once it is needed
} Document;

static bool open_document(Document *d)
{
    d->count = 0;
    if (d->file.len) d->native = renderer_open(d->file, &d->count);
#ifndef EMIPDF_NATIVE_ONLY
    if (d->file.len && !d->native) d->mu = fallback_open(d->file, &d->count);
#endif
    return (d->native || d->mu) && d->count > 0;
}

static void close_document(Document *d)
{
    renderer_close(d->native);
    fallback_close(d->mu);
    d->native = NULL;
    d->mu = NULL;
}

static bool draw(Document *d, int n, int side, Frame *im, bool *library)
{
    if (n > d->count) return false;
    if (d->native && render_page(d->native, n, side, im)) return true;
#ifndef EMIPDF_NATIVE_ONLY
    if (mem_page_over()) return false;
    int pages = d->count;
    if (!d->mu) d->mu = fallback_open(d->file, &pages);
    *library = d->mu && n <= pages && fallback_page(d->mu, n, side, im);
#endif
    return *library;
}

int main(int argc, char **argv)
{
    // The marks of a long page are kept and forgotten part by part. The C library
    // hands the memory back each time and has to fetch it again, page by page. It
    // keeps twice the size of the largest block it has seen come back: show it one.
    void *volatile block = malloc((size_t)2 << 20);
    free(block);
    setvbuf(stdout, NULL, _IOLBF, 0);
    puts("{\"paso\":\"motor\",\"nombre\":\"emiPDF\",\"version\":\"1.5.0\"}");
    int side = argc >= 5 ? positive(argv[2]) : 0;
    if (!side || side > 16384) {
        puts("{\"paso\":\"abrir\",\"error\":\"invalid arguments\"}");
        return 0;
    }
    signal(SIGALRM, timed_out);
    mem_at_end(out_of_memory);
    mem_stack_begins();
    start_timer(0, true);
    double start = now();
    int handle;
    Bytes file = map_file(argv[1], &handle);
    mem_mapped(file, handle);
    // Opening is the same work whatever page is asked for.
    Document doc = {.file = file};
    if (!open_document(&doc)) {
        puts("{\"paso\":\"abrir\",\"error\":\"cannot open document\"}");
    } else {
        printf("{\"paso\":\"abrir\",\"s\":%.7f,\"paginas\":%d}\n", now() - start, doc.count);
        for (int i = 4; i < argc; ++i) {
            const int n = positive(argv[i]);
            start_timer(n, i > 4);
            if (mem_page_over()) {
                // Nobody knows what the page before has left undone. So nothing of it stays.
                close_document(&doc);
                mem_next_page();
                open_document(&doc);
            }
            Frame frame = {0};
            start = now();
            bool library = false;
            const bool ok = n && draw(&doc, n, side, &frame, &library);
            double elapsed = now() - start;
            alarm(0);
            if (mem_page_over())
                fputs(timeout_msg, stdout);
            else if (ok && save_ppm(&frame, argv[3], n))
                printf("{\"paso\":\"pagina\",\"n\":%d,\"s\":%.7f,\"pt\":[%.5f,%.5f],\"px\":[%d,%d]%s}\n", n, elapsed,
                       frame.width, frame.height, frame.w, frame.h,
                       library ? ",\"mupdf\":true" : frame.lacking ? ",\"incompleta\":true" : "");
            else
                printf("{\"paso\":\"pagina\",\"n\":%d,\"error\":\"%s\"}\n", n,
                       ok ? "output failure" : "page unavailable");
            mem_picture_free(frame.data);
        }
    }
    close_document(&doc);
    mem_mapped((Bytes){0}, -1);
    if (file.len) munmap((void *)file.data, file.len);
    if (handle >= 0) close(handle);
    return 0;
}
