// SPDX-License-Identifier: AGPL-3.0-or-later
#include "filters.h"
#include "lex.h"
#include <string.h>

#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ && !defined(EMIPDF_SCALAR)
#define EIGHT_AT_ONCE
#endif
#define EACH(byte) (UINT64_C(0x0101010101010101) * (byte))

static inline uint64_t load8(const Byte *p)
{
    uint64_t x;
    memcpy(&x, p, 8);
    return x;
}

static bool padding(Bytes src, size_t from)
{
    while (from < src.len)
        if (!white(src.data[from++])) return false;
    return true;
}

// ---- Texts of digits ----
// Five digits in base 85 are four bytes, and two in base 16 are one (ISO 32000-1, 7.4.2 and
// 7.4.3). White space can be anywhere between them, and a z is a group of four zeros. So where
// a part of the text goes is known as soon as the digits before it are counted: first all parts
// are counted at once, then all are decoded at once, each into its own place.
enum { PARTS = 128, PART = 1 << 18 };
typedef struct {
    const Byte *from, *to;
    size_t digits, zeros;  // in this part, later in all before it
} Part;
typedef struct {
    bool hex;
    Byte *out;
    const Byte *end;  // of the text
    Part part[PARTS];
} Digits;

static inline unsigned nibble(Byte c)
{
    const unsigned lower = c | 32u;
    return digit(c) ? c - 48u : lower >= 'a' && lower <= 'f' ? lower - 'a' + 10 : 16;
}

typedef Byte Row __attribute__((vector_size(32)));
enum { ROW = sizeof(Row), ROWS = 255 };  // as many as a byte can count

// False if there is something else among them.
static bool count_rows(Part *part, const Byte *p, size_t rows, bool hex)
{
    Row digits = {0}, zeros = {0}, others = {0};
    for (; rows--; p += ROW) {
        Row c;
        memcpy(&c, p, ROW);
        const Row blank = (Row)((c & 0xdf) == 0) | ((Row)(c - 9 < 5) & (Row)(c != 11));
        const Row found = hex ? (Row)(c - '0' < 10) | (Row)((c | 32) - 'a' < 6) : (Row)(c - '!' < 85);
        const Row z = hex ? (Row){0} : (Row)(c == 'z');
        digits -= found;
        zeros -= z;
        others |= ~(blank | found | z);
    }
    uint64_t any[ROW / 8];
    memcpy(any, &others, ROW);
    if (any[0] | any[1] | any[2] | any[3]) return false;
    for (int i = 0; i < ROW; ++i) {
        part->digits += digits[i];
        part->zeros += zeros[i];
    }
    return true;
}

// Ends the part where the text ends.
static bool count_part(void *context, int index, int slot)
{
    (void)slot;
    Digits *d = context;
    Part *part = d->part + index;
    const Byte *p = part->from;
    for (size_t rows; (rows = (size_t)(part->to - p) / ROW); p += rows * ROW) {
        if (rows > ROWS) rows = ROWS;
        if (!count_rows(part, p, rows, d->hex)) break;
    }
    for (; p < part->to; ++p) {
        if (d->hex ? nibble(*p) < 16 : *p >= '!' && *p <= 'u') ++part->digits;
        else if (!d->hex && *p == 'z') ++part->zeros;
        else if (!white(*p)) break;
    }
    part->to = p;
    return true;
}

static inline Byte *put4(Byte *out, uint32_t v)
{
#ifdef EIGHT_AT_ONCE
    v = __builtin_bswap32(v);
    memcpy(out, &v, 4);
#else
    for (int i = 0; i < 4; ++i) out[i] = (Byte)(v >> (24 - 8 * i));
#endif
    return out + 4;
}

// One group, digit by digit. The last one can have less than five of them, but not one.
static bool group85(const Byte **at, const Byte *end, Byte **out)
{
    const Byte *p = *at;
    uint64_t v = 0;
    int n = 0;
    for (; n < 5 && p < end; ++p) {
        if (white(*p)) continue;
        if (*p == 'z') return false;
        v = 85 * v + *p - '!';
        ++n;
    }
    for (int i = n; i < 5; ++i) v = 85 * v + 84;
    for (int i = 0; i + 1 < n; ++i) *(*out)++ = (Byte)(v >> (24 - 8 * i));
    *at = p;
    return v <= UINT32_MAX;
}

// The groups that begin before to. The last of them may go on behind it.
static bool groups85(const Byte *p, const Byte *to, const Byte *end, Byte *out)
{
    while (p < to) {
#ifdef EIGHT_AT_ONCE
        if (end - p >= 8) {
            // Values above 84 get the highest bit, right up to the first byte that is no digit.
            const uint64_t high = EACH(0x80) >> 24, up = EACH(0x7f - 84);
            uint64_t text = load8(p), x = text - EACH('!'), other = (x | (x + up)) & high;
            int taken = 5;
            // Close the gap where a line ends.
            while (__builtin_expect(other != 0, 0) && taken < 8) {
                const int k = __builtin_ctzll(other) & ~7;
                const uint64_t before = (UINT64_C(1) << k) - 1;
                if (!k || !white((Byte)(text >> k))) break;
                text = (text & before) | (text >> 8 & ~before);
                x = text - EACH('!');
                other = (x | (x + up)) & high;
                ++taken;
            }
            if (__builtin_expect(!other, 1)) {
                // Two pairs of digits, then four digits, then five.
                const uint64_t pairs = (x & 0x00ff00ff) * 85 + (x >> 8 & 0x00ff00ff);
                const uint64_t v = ((pairs & 0xffff) * 7225 + (pairs >> 16)) * 85 + (x >> 32 & 0xff);
                if (v > UINT32_MAX) return false;
                out = put4(out, (uint32_t)v);
                p += taken;
                continue;
            }
        }
#endif
        if (*p == 'z') out = put4(out, 0);
        if (*p == 'z' || white(*p)) ++p;
        else if (!group85(&p, end, &out)) return false;
    }
    return true;
}

#ifdef EIGHT_AT_ONCE
// The highest bit of all bytes from lo to hi.
static inline uint64_t within(uint64_t x, Byte lo, Byte hi)
{
    const uint64_t low = x & EACH(0x7f);
    return ((low | EACH(0x80)) - EACH(lo)) & ~(low + EACH(0x7f - hi)) & ~x & EACH(0x80);
}
#endif

static void groups16(const Byte *p, const Byte *to, const Byte *end, Byte *out)
{
    while (p < to) {
#ifdef EIGHT_AT_ONCE
        if (to - p >= 8) {
            uint64_t x = load8(p);
            if ((within(x, '0', '9') | within(x | EACH(32), 'a', 'f')) == EACH(0x80)) {
                x = (x & EACH(15)) + 9 * (x >> 6 & EACH(1));
                x = (x << 4 | x >> 8) & UINT64_C(0x00ff00ff00ff00ff);
                x = (x | x >> 8) & UINT64_C(0x0000ffff0000ffff);
                const uint32_t four = (uint32_t)(x | x >> 16);
                memcpy(out, &four, 4);
                p += 8;
                out += 4;
                continue;
            }
        }
#endif
        if (white(*p)) {
            ++p;
            continue;
        }
        const unsigned first = nibble(*p++);
        while (p < end && white(*p)) ++p;
        *out++ = (Byte)(first << 4 | (p < end ? nibble(*p++) : 0));
    }
}

static bool decode_part(void *context, int index, int slot)
{
    (void)slot;
    const Digits *d = context;
    const Part *part = d->part + index;
    const unsigned size = d->hex ? 2 : 5;
    const Byte *p = part->from;
    // The rest of a group belongs to the part where it began.
    unsigned begun = part->digits % size;
    const size_t before = part->digits / size + (begun > 0);
    for (; begun && p < part->to; ++p) {
        if (white(*p)) continue;
        if (*p == 'z') return false;
        begun = (begun + 1) % size;
    }
    if (!d->hex) return groups85(p, part->to, d->end, d->out + 4 * (before + part->zeros));
    groups16(p, part->to, d->end, d->out + before);
    return true;
}

static bool from_digits(Bytes src, Buffer *out, size_t limit, bool hex, Pool *pool)
{
    const Byte *const stop = src.data + src.len;
    const size_t whole = src.len / PART, most = 4 * (size_t)pool_threads(pool);
    const int count = whole < 2 ? 1 : (int)(whole < most ? whole : most < PARTS ? most : PARTS);
    Digits d;
    d.hex = hex;
    for (int i = 0; i < count; ++i) {
        const Byte *from = i ? d.part[i - 1].to : src.data;
        d.part[i] = (Part){from, i + 1 < count ? from + src.len / (size_t)count : stop, 0, 0};
    }
    if (!parallel(pool, count, count_part, &d)) return false;
    size_t digits = 0, zeros = 0;
    int used = 0;
    for (bool more = true; more && used < count; ++used) {
        Part *part = d.part + used;
        const Part own = *part;
        part->digits = digits;
        part->zeros = zeros;
        digits += own.digits;
        zeros += own.zeros;
        more = own.to == (used + 1 < count ? part[1].from : stop);
    }
    // The mark of the end has to be there. What follows it is not part of the data.
    d.end = d.part[used - 1].to;
    const size_t left = (size_t)(stop - d.end), odd = digits % 5;
    if (hex ? !left || *d.end != '>' : left < 2 || d.end[0] != '~' || d.end[1] != '>' || odd == 1) return false;
    const size_t size = hex ? (digits + 1) / 2 : 4 * (digits / 5 + zeros) + (odd ? odd - 1 : 0);
    if (!size) return true;
    if (size > limit || !reserve(out, size, size)) return false;
    mem_dense(out->data);
    d.out = out->data;
    if (!parallel(pool, used, decode_part, &d)) return false;
    out->len = size;
    return true;
}

bool filter_peek(Encoding kind, Bytes data, Buffer *out)
{
    Digits d;
    Part *part = d.part;
    d.hex = kind == HEX_FILTER;
    *part = (Part){data.data, data.data + data.len, 0, 0};
    if (out->len || (!d.hex && kind != A85_FILTER) || !count_part(&d, 0, 0)) return false;
    // Without the group that is cut in two.
    for (size_t odd = part->digits % (d.hex ? 2 : 5); odd; --odd) {
        while (white(*--part->to)) {}
        if (*part->to == 'z') return false;
    }
    const size_t size = d.hex ? part->digits / 2 : 4 * (part->digits / 5 + part->zeros);
    if (!size || !reserve(out, size, size)) return false;
    part->digits = part->zeros = 0;
    d.end = part->to;
    d.out = out->data;
    if (!decode_part(&d, 0, 0)) return false;
    out->len = size;
    return true;
}

// ---- Runs ----
// The first byte of a run tells its length here and in the source (ISO 32000-1, 7.4.5).
// So all can be measured without a look at what they say.
typedef struct {
    Bytes src;
    Byte *out;
    int count;
    struct {
        size_t from, at;
    } part[PARTS + 1];
} Runs;

static bool run_part(void *context, int index, int slot)
{
    (void)slot;
    const Runs *r = context;
    const Byte *p = r->src.data + r->part[index].from;
    Byte *q = r->out + r->part[index].at, *end = r->out + r->part[index + 1].at;
    while (q < end) {
        const unsigned c = *p++, n = c < 128 ? c + 1 : 257 - c;
        if (c < 128) memcpy(q, p, n);
        else memset(q, *p, n);
        p += c < 128 ? n : 1;
        q += n;
    }
    return true;
}

static bool runs(Bytes src, Buffer *out, size_t limit, Pool *pool)
{
    Runs r;
    const size_t step = src.len / PARTS + PART;
    size_t from = 0, size = 0;
    int count = 0;
    while (from < src.len && src.data[from] != 128) {
        if (from >= step * (size_t)count) {
            r.part[count].from = from;
            r.part[count++].at = size;
        }
        const unsigned c = src.data[from], n = c < 128 ? c + 1 : 257 - c;
        from += c < 128 ? n + 1 : 2;
        size += n;
    }
    if (from >= src.len || !padding(src, from + 1)) return false;
    if (!size) return true;
    if (size > limit || !reserve(out, size, size)) return false;
    r.part[count].at = size;
    r.src = src;
    r.out = out->data;
    if (!parallel(pool, count, run_part, &r)) return false;
    out->len = size;
    return true;
}

// ---- LZW ----
// The bits from here on, the first one highest. Behind the end there are zeros.
static inline uint32_t bits_from(Bytes src, size_t bit)
{
    const size_t at = bit / 8;
    Byte b[4] = {0};
    if (at + 4 <= src.len) memcpy(b, src.data + at, 4);
    else if (at < src.len) memcpy(b, src.data + at, src.len - at);
    return ((uint32_t)b[0] << 24 | (uint32_t)b[1] << 16 | (uint32_t)b[2] << 8 | b[3]) << bit % 8;
}

static inline void repeat(Byte *to, const Byte *from, size_t n, size_t room)
{
    typedef uint64_t Two __attribute__((vector_size(16)));
    if (room >= n + sizeof(Two))
        for (size_t i = 0; i < n; i += sizeof(Two)) {
            Two t;
            memcpy(&t, from + i, sizeof t);
            memcpy(to + i, &t, sizeof t);
        }
    else
        for (size_t i = 0; i + 1 < n; ++i) to[i] = from[i];
    // It is the first one here if the string is the one before and one byte more.
    to[n - 1] = from[n - 1];
}

// A string is the one written before and one byte more, the first of the string behind it. So
// each lies somewhere in what is written, and the dictionary has the places. Code 256 empties it,
// 257 is the end, and 258 is the first string (ISO 32000-1, 7.4.4).
static bool lzw(Bytes src, Buffer *out, size_t limit, bool early)
{
    enum { CODES = 4096, AHEAD = 2 * CODES };
    size_t place[CODES], bit = 0, prior = 0, n = 0;
    uint16_t size[CODES];
    unsigned next = 258, width = 9, len = 0;  // len: of the string before, if there is one
    Byte *text = out->data;
    for (;;) {
        const unsigned code = bits_from(src, bit) >> (32 - width);
        bit += width;
        if (bit > 8 * src.len) return false;
        if (code == 257) {
            out->len = n;
            return padding(src, (bit + 7) / 8);
        }
        if (code == 256) {
            next = 258;
            width = 9;
            len = 0;
            continue;
        }
        if (len && next < CODES) {
            place[next] = prior;
            size[next++] = (uint16_t)(len + 1);
            if (width < 12 && next + early == 1u << width) ++width;
        }
        if (code >= next || (!len && code > 255)) return false;
        len = code < 256 ? 1 : size[code];
        if (out->cap - n < len + 16) {
            if (!reserve(out, n + AHEAD, limit) && !reserve(out, n + len, limit)) return false;
            text = out->data;
        }
        if (code < 256) text[n] = (Byte)code;
        else repeat(text + n, text + place[code], len, out->cap - n);
        prior = n;
        n += len;
    }
}

bool filter_decode(Encoding kind, Bytes data, Buffer *out, size_t limit, bool early_change, Pool *pool)
{
    if (out->len) return false;
    bool ok = false;
    switch (kind) {
    case HEX_FILTER:
    case A85_FILTER: ok = from_digits(data, out, limit, kind == HEX_FILTER, pool); break;
    case RUN_FILTER: ok = runs(data, out, limit, pool); break;
    case LZW_FILTER: ok = lzw(data, out, limit, early_change); break;
    }
    if (!ok) out->len = 0;
    return ok;
}

bool tiff_rows(Buffer *data, size_t columns, size_t colors, unsigned bits)
{
    if (!columns || !colors || colors > 32 || columns > (1u << 28) || !bits || bits > 16 || (bits & (bits - 1)))
        return false;
    size_t samples = columns * colors, stride = (samples * bits + 7) / 8;
    if (data->len % stride) return false;
    for (size_t y = 0; y < data->len; y += stride) {
        Byte *row = data->data + y;
        if (bits == 8) {
            for (size_t i = colors; i < samples; ++i) row[i] += row[i - colors];
        } else if (bits == 16) {
            for (size_t i = 2 * colors; i < stride; i += 2) {
                size_t j = i - 2 * colors;
                unsigned v = (row[i] << 8) + row[i + 1] + (row[j] << 8) + row[j + 1];
                row[i] = (Byte)(v >> 8);
                row[i + 1] = (Byte)v;
            }
        } else {
            // Read the already reconstructed sample of this component.
            unsigned mask = (1u << bits) - 1;
            for (size_t i = colors * bits; i < samples * bits; i += bits) {
                size_t j = i - colors * bits;
                unsigned l = 8 - bits - (i & 7), r = 8 - bits - (j & 7);
                unsigned v = ((row[i / 8] >> l) + (row[j / 8] >> r)) & mask;
                row[i / 8] = (Byte)((row[i / 8] & ~(mask << l)) | (v << l));
            }
        }
    }
    return true;
}
