// SPDX-License-Identifier: AGPL-3.0-or-later
#include "flate.h"
#include <stdio.h>
#include <string.h>

static bool collect(void *ctx, Bytes part) { return append(ctx, part.data, part.len, 64u << 20); }

// Two independent members must restart their windows, report their
// boundaries in order and agree with serial output. The second member
// alone is corrupted in the last pass.
static bool members(Pool *pool, Bytes in, const Buffer *expected)
{
    Buffer second = {0};
    if (!append(&second, in.data, in.len, 64u << 20) || !append(&second, "\r\n", 2, 64u << 20)) return false;
    Bytes streams[2] = {in, bytes(&second)};
    bool ok = true;
    for (int pass = 0; pass < 3 && ok; ++pass) {
        size_t limit = 2 * expected->len - (pass == 1);
        if (pass == 2) second.data[in.len - 1] ^= 1;
        int n;
        FlateFlow *flow = flate_start(streams, 2, limit, pool, &n);
        if (!flow) continue;
        int members_seen = 0;
        size_t off = 0;
        for (int k = 0; k < n; ++k) {
            Buffer b = {0};
            bool first;
            if (!flate_next(flow, &b, &first)) break;
            if (first) {
                if (members_seen && off != expected->len) ok = false;
                ++members_seen;
                off = 0;
            }
            if (!members_seen || b.len > expected->len - off || memcmp(b.data, expected->data + off, b.len)) ok = false;
            off += b.len;
            discard(&b);
            if (!ok) break;
        }
        bool complete = flate_end(flow);
        if (complete != (pass == 0) || (complete && (members_seen != 2 || off != expected->len))) ok = false;
    }
    discard(&second);
    return ok;
}

// The caller owns each fragment. Zero means that no split is available.
static int split_whole(Bytes in, Buffer *fragments, size_t limit, Pool *pool)
{
    int n = 0, count = 0;
    FlateFlow *f = flate_start(&in, 1, limit, pool, &n);
    if (!f) return 0;
    while (count < n) {
        fragments[count] = (Buffer){0};
        if (!flate_next(f, fragments + count, NULL)) break;
        ++count;
    }
    if (flate_end(f)) return n;
    for (int i = 0; i < count; ++i) discard(fragments + i);
    return 0;
}

int main(int argc, char **argv)
{
    size_t max = argc > 1 ? strtoul(argv[1], NULL, 10) : 64u << 20;
    Buffer input = {0}, out = {0}, copy = {0};
    Byte block[4096];
    size_t n;
    while ((n = fread(block, 1, sizeof block, stdin)))
        if (!append(&input, block, n, 64u << 20)) return 3;
    Pool *pool = pool_create();
    bool ok = flate(bytes(&input), &out, max, pool);
    Byte prefix[4096];
    size_t peek = flate_peek(bytes(&input), prefix, sizeof prefix);
    if (peek > sizeof prefix || (ok && (peek > out.len || (peek && memcmp(prefix, out.data, peek)) ||
                                        (out.len <= sizeof prefix && peek != out.len))))
        return 9;
    if (input.len > (512u << 10)) {
        Buffer fragments[FLATE_FRAGMENTS] = {0};
        int total = split_whole(bytes(&input), fragments, max, pool);
        size_t used = 0;
        for (int i = 0; i < total; ++i) {
            Buffer *p = fragments + i;
            if (!ok || p->len > out.len - used || memcmp(p->data, out.data + used, p->len)) return 5;
            used += p->len;
            discard(p);
        }
        if (total && used != out.len) return 6;
        if (total && !members(pool, bytes(&input), &out)) return 7;
        int nwindow;
        FlateFlow *window = flate_window(bytes(&input), max, pool, &nwindow);
        if (window) {
            used = 0;
            bool matched = true;
            for (int j = 0; j < nwindow; ++j) {
                Bytes part;
                Buffer memory = {0};
                if (!flate_borrow(window, &part, &memory)) break;
                if (ok && (part.len > out.len - used || memcmp(part.data, out.data + used, part.len))) matched = false;
                used += part.len;
                flate_recycle(window, &memory);
                if (!matched) break;
            }
            if (flate_end(window) && (!ok || used != out.len || !matched)) return 8;
        }
    }
    pool_drop(pool);
    bool send = flate_send(bytes(&input), collect, &copy, max);
    if (ok != send || (ok && (copy.len != out.len || (out.len && memcmp(copy.data, out.data, out.len))))) return 2;
    if (ok && out.len) fwrite(out.data, 1, out.len, stdout);
    discard(&input);
    discard(&copy);
    discard(&out);
    if (mem_used()) return 4;
    return ok ? 0 : 1;
}
