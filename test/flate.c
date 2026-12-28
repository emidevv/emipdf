// SPDX-License-Identifier: AGPL-3.0-or-later
#include "flate.h"
#include <stdio.h>
#include <string.h>

static bool collect(void *ctx, Bytes part) { return append(ctx, part.data, part.len, 64u << 20); }

// The parts of a text of one or two passages, one behind the other, are what serial decoding gives.
static bool split_text(const Passage *in, int n, const Buffer *expected, size_t limit, bool right, Pool *pool)
{
    FlateFlow *flow = flate_start(in, n, limit, pool);
    if (!flow) return true;
    size_t off = 0;
    int seen = 0;
    bool same = true;
    for (Buffer b = {0}; same; discard(&b)) {
        bool first;
        if (!flate_next(flow, &b, &first) || !b.len) break;
        if (first && seen++) off += off < expected->len && expected->data[off] == '\n';
        same = seen && b.len <= expected->len - off && !memcmp(b.data, expected->data + off, b.len);
        off += b.len;
    }
    return flate_end(flow) == right && same && (!right || off == expected->len);
}

// Two independent passages must restart their windows. The second alone is corrupted in the last pass.
static bool passages(Pool *pool, Bytes in, const Buffer *expected)
{
    enum { ALL = 64u << 20 };
    Buffer second = {0}, both = {0};
    if (!append(&second, in.data, in.len, ALL) || !append(&second, "\r\n", 2, ALL)) return false;
    if (!append(&both, expected->data, expected->len, 2 * ALL) || !append(&both, "\n", 1, 2 * ALL) ||
        !append(&both, expected->data, expected->len, 2 * ALL))
        return false;
    const Passage text[2] = {{in, true}, {bytes(&second), true}};
    bool ok = split_text(text, 2, &both, both.len, true, pool) &&
              split_text(text, 2, &both, 2 * expected->len - 1, false, pool);
    second.data[in.len - 1] ^= 1;
    ok = ok && split_text(text, 2, &both, both.len, false, pool);
    discard(&second);
    discard(&both);
    return ok;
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
        const Passage one = {bytes(&input), true};
        if (!split_text(&one, 1, &out, max, ok, pool)) return 5;
        if (ok && !passages(pool, bytes(&input), &out)) return 7;
        FlateFlow *window = flate_window(bytes(&input), max, pool);
        if (window) {
            size_t used = 0;
            bool matched = true;
            for (;;) {
                Bytes part;
                Buffer memory = {0};
                if (!flate_borrow(window, &part, &memory) || !part.len) break;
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
