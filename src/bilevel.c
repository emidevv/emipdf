// SPDX-License-Identifier: AGPL-3.0-or-later
#include "bilevel.h"
#include "jbig2.h"
#include "native_fitz.h"
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_SEGMENTS = 4096, MAX_ENCODED = 16u << 20 };

static uint32_t integer(const Byte *p, unsigned n)
{
    uint32_t x = 0;
    for (unsigned j = 0; j < n; ++j) x = 256 * x + p[j];
    return x;
}

static bool has_id(const uint32_t *seen, int count, uint32_t ref, bool sorted)
{
    if (sorted) {
        int lo = 0, hi = count;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (seen[mid] < ref) lo = mid + 1;
            else hi = mid;
        }
        return lo < count && seen[lo] == ref;
    }
    for (int i = 0; i < count; ++i)
        if (seen[i] == ref) return true;
    return false;
}

// The pixels that the decoder will go through for a segment. It makes up what
// the data does not hold, and would do so for hours: infinite if there are more
// symbols than bits, with some to spare for very even ones.
static double effort(unsigned type, const Byte *p, size_t n, double area)
{
    double most = 8. * n + 256;
    if (type == 0 && n >= 2) {
        unsigned flags = integer(p, 2);
        size_t at = 2 + (flags & 1 ? 0 : flags >> 10 & 3 ? 2 : 8) + ((flags & 2) && !(flags >> 12 & 1) ? 4 : 0);
        return n >= at + 8 && integer(p + at + 4, 4) > most ? INFINITY : 0;
    }
    if (type == 16 && n >= 7) return (double)p[1] * p[2] * (integer(p + 3, 4) + 1.);
    if (type < 4 || type > 43 || n < 18) return 0;
    double work = (double)integer(p, 4) * integer(p + 4, 4);
    if (type < 8 && n >= 19) {
        unsigned flags = integer(p + 17, 2);
        size_t at = 19 + (flags & 1 ? 2 : 0) + ((flags & 2) && !(flags >> 15) ? 4 : 0);
        if (n >= at + 4 && integer(p + at, 4) > most + area / 16) return INFINITY;
    }
    if (type >= 20 && type < 24 && n >= 26) work += (double)integer(p + 18, 4) * integer(p + 22, 4);
    return work;
}

// In embedded organization the stream contains segment headers and data,
// with no standalone file header. The long count field is followed by
// count + 1 retention flags rounded UP to bytes. MuPDF 1.28's embedded
// decoder consumes only the complete octets in this field. Adapt that
// private input copy, retaining the segment ids, lengths and coded data.
static bool segments(Bytes src, Buffer *out, int width, int height, double *work, uint32_t *seen, int *seen_count,
                     bool is_globals, bool has_globals)
{
    int local_count = 0;
    bool ended = false;
    bool sorted = !has_globals;
    while (src.len) {
        if (ended || src.len < 11 || *seen_count >= MAX_SEGMENTS) return false;
        const Byte *p = src.data;
        uint32_t id = integer(p, 4);
        unsigned type = p[4] & 63;
        if (id == UINT32_MAX) return false;
        if (sorted && *seen_count && id <= seen[*seen_count - 1]) return false;
        if (!sorted && has_id(seen, *seen_count, id, false)) return false;
        if (!is_globals) {
            if (!local_count) {
                if (type != 48) return false;
            } else if (type != 0 && type != 4 && type != 6 && type != 7 && type != 16 && type != 20 && type != 22 &&
                       type != 23 && type != 36 && type != 38 && type != 39 && type != 40 && type != 42 && type != 43 &&
                       type != 49 && type != 50 && type != 51 && type != 53 && type != 62)
                return false;
        } else {
            if (type == 48 || type == 49 || type == 51) return false;
        }
        unsigned nr = p[5] >> 5, ibytes = id <= 256 ? 1 : id <= 65536 ? 2 : 4;
        unsigned pbytes = (p[4] & 64) ? 4 : 1;
        size_t pos = 6;
        bool partial = false;
        if (nr == 7) {
            nr = integer(p + 5, 4) & 0x1fffffff;
            if (nr < 5 || nr > MAX_SEGMENTS) return false;
            pos = 9 + (nr + 8) / 8;
            partial = (nr + 1) % 8 != 0;
        } else if (nr > 4) return false;
        size_t head = pos + nr * ibytes + pbytes + 4;
        if (head > src.len || nr > (unsigned)*seen_count) return false;
        for (unsigned i = 0; i < nr; ++i) {
            uint32_t ref = integer(p + pos + i * ibytes, ibytes);
            if (!has_id(seen, *seen_count, ref, sorted)) return false;
        }
        uint32_t page_assoc = integer(p + head - 4 - pbytes, pbytes);
        if (is_globals ? (page_assoc != 0) : (page_assoc != 1 && page_assoc != 0)) return false;
        size_t n = integer(p + head - 4, 4);
        if (n > src.len - head) return false;
        if (type == 48 &&
            (n != 19 || integer(p + head, 4) != (unsigned)width || integer(p + head + 4, 4) != (unsigned)height))
            return false;
        *work += effort(type, p + head, n, (double)width * height);
        if (type == 49) {
            if (nr || n) return false;
            ended = true;
        }
        if (!append(out, p, pos - partial, MAX_ENCODED) || !append(out, p + pos, head + n - pos, MAX_ENCODED))
            return false;
        seen[(*seen_count)++] = id;
        ++local_count;
        src.data += head + n;
        src.len -= head + n;
    }
    return is_globals ? true : local_count > 0;
}

static pthread_mutex_t jbig2_lock = PTHREAD_MUTEX_INITIALIZER;
static fz_alloc_context jbig2_alloc;
static fz_context *jbig2_ctx;
static bool jbig2_atexit;

static void jbig2_shutdown(void)
{
    pthread_mutex_lock(&jbig2_lock);
    if (jbig2_ctx) {
        fz_drop_context(jbig2_ctx);
        jbig2_ctx = NULL;
    }
    pthread_mutex_unlock(&jbig2_lock);
}

static bool decode_bitmap(Bytes raw, Bytes globals_bytes, Byte *bits, size_t size)
{
    pthread_mutex_lock(&jbig2_lock);
    if (!jbig2_ctx) {
        jbig2_ctx = native_fitz(&jbig2_alloc);
        if (jbig2_ctx && !jbig2_atexit) {
            atexit(jbig2_shutdown);
            jbig2_atexit = true;
        }
    }
    fz_context *ctx = jbig2_ctx;
    if (!ctx) {
        pthread_mutex_unlock(&jbig2_lock);
        return false;
    }
    bool ok = false, threw = false;
    fz_stream *input = NULL, *stream = NULL;
    fz_buffer *gbuf = NULL;
    fz_jbig2_globals *gobj = NULL;
    fz_var(input);
    fz_var(stream);
    fz_var(gbuf);
    fz_var(gobj);
    fz_var(ok);
    fz_var(threw);
    fz_try(ctx)
    {
        if (globals_bytes.len) {
            gbuf = fz_new_buffer_from_shared_data(ctx, globals_bytes.data, globals_bytes.len);
            gobj = fz_load_jbig2_globals(ctx, gbuf);
        }
        input = fz_open_memory(ctx, raw.data, raw.len);
        stream = fz_open_jbig2d(ctx, input, gobj, 1);
        Byte extra;
        ok = fz_read(ctx, stream, bits, size) == size && !fz_read(ctx, stream, &extra, 1);
    }
    fz_always(ctx)
    {
        fz_drop_stream(ctx, stream);
        fz_drop_stream(ctx, input);
        fz_drop_jbig2_globals(ctx, gobj);
        fz_drop_buffer(ctx, gbuf);
    }
    fz_catch(ctx)
    {
        fz_report_error(ctx);
        ok = false;
        threw = true;
    }
    if (threw) {
        fz_drop_context(jbig2_ctx);
        jbig2_ctx = NULL;
    }
    pthread_mutex_unlock(&jbig2_lock);
    return ok;
}

Jbig2Status jbig2_decode(File *f, Obj d, Bytes raw, int width, int height, Buffer *out)
{
    if (width <= 0 || height <= 0 || width > 32768 || height > 32768 || (size_t)width * (size_t)height > (1u << 29) ||
        raw.len > MAX_ENCODED)
        return JBIG2_FAIL;
    // ISO 32000-1, 7.4.7 requires embedded organization. The JBIG2
    // file identifier is unambiguous: its fifth byte would be reserved
    // segment type 13 in an embedded stream. This invalid image has no
    // mark. Do not reinterpret a complete standalone file as a segment.
    static const Byte file_id[] = {0x97, 'J', 'B', '2', 13, 10, 26, 10};
    if (raw.len >= sizeof file_id && !memcmp(raw.data, file_id, sizeof file_id)) return JBIG2_EMPTY;

    Obj dp = get(f, d, "DecodeParms");
    if (dp.kind == ARRAY) {
        Lexer list = elements(dp);
        Obj last = {0}, v;
        while ((v = object(&list)).kind) last = v;
        dp = resolve(f, last);
    }
    if (word(dp, "null")) dp = (Obj){0};
    Obj gdict = dp.kind == DICT ? get(f, dp, "JBIG2Globals") : (Obj){0};
    if (word(gdict, "null")) gdict = (Obj){0};

    Buffer gdec = {0}, gadapted = {0}, local = {0};
    size_t stride = ((size_t)width + 7) / 8;
    size_t total = stride * (size_t)height;
    bool ok = reserve(out, total + 8, total + 8), endless = false;  // codec.c adds eight bytes
    if (ok && gdict.kind) ok = gdict.kind == DICT && decode_stream(f, gdict, &gdec, MAX_ENCODED);
    Keepsake *keep = gdec.len ? pool_keepsake(file_pool(f), KEEP_JBIG2) : NULL;
    if (ok && !jbig2_shared(raw, bytes(&gdec), width, height, out->data, keep, file_pool(f))) {
        uint32_t *seen = mem_new(MAX_SEGMENTS, sizeof *seen);
        int seen_count = 0;
        double work = 0;
        ok = seen &&
             (!gdict.kind || segments(bytes(&gdec), &gadapted, width, height, &work, seen, &seen_count, true, true)) &&
             segments(raw, &local, width, height, &work, seen, &seen_count, false, gdict.kind != 0);
        // As above, nothing is drawn. The other decoder would not be faster.
        endless = work > 16. * width * height + (1 << 26);
        if (ok && !endless) ok = decode_bitmap(bytes(&local), bytes(&gadapted), out->data, total);
        mem_free(seen);
    }
    if (ok && !endless) out->len = total;
    discard(&gdec);
    discard(&gadapted);
    discard(&local);
    return endless ? JBIG2_EMPTY : ok ? JBIG2_OK : JBIG2_FAIL;
}
