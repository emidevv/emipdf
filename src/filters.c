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

static void write_runs(const Byte *p, Byte *q, const Byte *end)
{
    while (q < end) {
        const unsigned c = *p++, n = c < 128 ? c + 1 : 257 - c;
        if (c < 128) memcpy(q, p, n);
        else memset(q, *p, n);
        p += c < 128 ? n : 1;
        q += n;
    }
}

static bool run_part(void *context, int index, int slot)
{
    (void)slot;
    const Runs *r = context;
    write_runs(r->src.data + r->part[index].from, r->out + r->part[index].at, r->out + r->part[index + 1].at);
    return true;
}

// Goes on over runs until the data reach so far or their text is as long as that, or to the mark of the end.
static void pass_runs(Bytes src, size_t far, size_t enough, size_t *from, size_t *size)
{
    size_t at = *from, n = *size;
    while (at < far && n < enough && src.data[at] != 128) {
        const unsigned c = src.data[at], k = c < 128 ? c + 1 : 257 - c;
        at += c < 128 ? k + 1 : 2;
        n += k;
    }
    *from = at;
    *size = n;
}

static bool runs(Bytes src, Buffer *out, size_t limit, Pool *pool)
{
    Runs r = {.src = src};
    const size_t step = src.len / PARTS + PART;
    size_t from = 0, size = 0;
    int count = 0;
    while (from < src.len && src.data[from] != 128) {
        r.part[count].from = from;
        r.part[count++].at = size;
        const size_t far = step * (size_t)count;
        pass_runs(src, far < src.len ? far : src.len, SIZE_MAX, &from, &size);
    }
    if (from > src.len) return false;
    if (!size) return true;
    if (size > limit || !reserve(out, size, size)) return false;
    r.part[count].at = size;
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
enum { CODES = 4096, AHEAD = 2 * CODES };
typedef struct {
    size_t bit;                 // of the next code
    size_t first, prior;        // in the text: what follows the last code 256, and the string before
    unsigned next, width, len;  // len: of the string before, if there is one
    bool over, cut;             // cut: the data end without the last code
    size_t place[CODES];
    uint16_t size[CODES];
} Words;

static void empty_words(Words *w, size_t bit, size_t text)
{
    w->bit = bit;
    w->first = text;
    w->next = 258;
    w->width = 9;
    w->len = 0;
    w->over = w->cut = false;
}

static bool all_pieces(Encoding kind, Bytes src, Buffer *out, size_t limit, bool early, Pool *pool);

static bool no_words(const Words *w) { return w->next == 258 && !w->len; }

// Goes on until there is enough text, or to the end, or behind a code 256 that ends at the bit stop or later.
static bool read_words(Words *w, Bytes src, bool early, size_t stop, size_t enough, Buffer *out, size_t limit)
{
    size_t bit = w->bit, prior = w->prior, n = out->len;
    unsigned next = w->next, width = w->width, len = w->len;
    Byte *text = out->data;
    while (n < enough) {
        const unsigned code = bits_from(src, bit) >> (32 - width);
        bit += width;
        if (bit > 8 * src.len || code == 257) {
            w->over = true;
            w->cut = bit > 8 * src.len;
            break;
        }
        if (code == 256) {
            next = 258;
            width = 9;
            len = 0;
            w->first = n;
            if (bit >= stop) break;
            continue;
        }
        if (len && next < CODES) {
            w->place[next] = prior;
            w->size[next++] = (uint16_t)(len + 1);
            if (width < 12 && next + early == 1u << width) ++width;
        }
        if (code >= next || (!len && code > 255)) return false;
        len = code < 256 ? 1 : w->size[code];
        if (out->cap - n < len + 16) {
            if (!reserve(out, n + AHEAD, limit) && !reserve(out, n + len, limit)) return false;
            text = out->data;
        }
        if (code < 256) text[n] = (Byte)code;
        else repeat(text + n, text + w->place[code], len, out->cap - n);
        prior = n;
        n += len;
    }
    w->bit = bit;
    w->prior = prior;
    w->next = next;
    w->width = width;
    w->len = len;
    out->len = n;
    return true;
}

static bool lzw(Bytes src, Buffer *out, size_t limit, bool early, Pool *pool)
{
    enum { LONG = 1 << 20 };
    if (src.len >= LONG && pool) return all_pieces(LZW_FILTER, src, out, limit, early, pool);
    Words w;
    empty_words(&w, 0, 0);
    return read_words(&w, src, early, SIZE_MAX, SIZE_MAX, out, limit) && !w.cut && padding(src, (w.bit + 7) / 8);
}

// Whether many codes could follow with an empty dictionary. As each can only name what came before
// it, there is hardly another place where they can.
static bool words_follow(Bytes src, size_t bit, bool early)
{
    unsigned next = 258, width = 9;
    for (int i = 0; i < 256; ++i) {
        const unsigned code = bits_from(src, bit) >> (32 - width);
        bit += width;
        if (bit > 8 * src.len || code >= next + (i > 0) || (!i && code > 255)) return false;
        if (code == 256 || code == 257) return i > 32;
        if (i && ++next + early == 1u << width) ++width;
    }
    return true;
}

// The end of the first code 256 from one bit to another. Whatever its width is, its last bits are 1 0000 0000.
static size_t find_empty(Bytes src, size_t from, size_t to, bool early)
{
    for (size_t at = from / 8 < 2 ? 0 : from / 8 - 2; at < src.len && 8 * at < to; at += 6) {
        uint64_t x = 0;
        for (size_t k = at; k < at + 8; ++k) x = x << 8 | (k < src.len ? src.data[k] : 0);
        uint64_t zeros = ~x & ~x << 1;  // here and in the next bit, then in the next four and eight
        zeros &= zeros << 2;
        zeros &= zeros << 4;
        for (uint64_t hits = x >> 1 & zeros & ~UINT64_C(0x7FFF); hits;) {
            const int bit = 63 - __builtin_clzll(hits);
            const size_t end = 8 * at + 71 - (size_t)bit;
            hits ^= UINT64_C(1) << bit;
            if (end >= from && end < to && words_follow(src, end, early)) return end;
        }
    }
    return to;
}

bool filter_decode(Encoding kind, Bytes data, Buffer *out, size_t limit, bool early_change, Pool *pool)
{
    if (out->len) return false;
    bool ok = false;
    switch (kind) {
    case HEX_FILTER:
    case A85_FILTER: ok = from_digits(data, out, limit, kind == HEX_FILTER, pool); break;
    case RUN_FILTER: ok = runs(data, out, limit, pool); break;
    case LZW_FILTER: ok = lzw(data, out, limit, early_change, pool); break;
    }
    if (!ok) out->len = 0;
    return ok;
}

// ---- Long texts ----
// Their pieces are decoded ahead, in steps of so many bytes. Runs are passed over once more before
// that, so it is known where a piece begins. One of LZW data begins behind a code 256 and ends
// behind the first one that lies in the next piece. No mark leads to these codes, so a thread looks for one,
// and the piece before has to arrive there. Otherwise that was a wrong guess, and the piece is decoded again.
enum { PIECES = 16, STEP = 4 << 20, LEAST_CUT = 64 << 10, MOST_CUT = 1 << 20 };
typedef struct {
    Ticket ticket;
    const FilterFlow *flow;
    size_t from, to;  // of its data, in bits for LZW
    size_t size;      // of the text of runs
    size_t kept;      // of the text: what is there only because words refer to it
    Buffer text;
    Words words;
    bool found, checked;  // where it begins; that the one before ends there
    bool ok;
} FlowPiece;
struct FilterFlow {
    Encoding kind;
    Bytes data;
    bool early, cut_all, over, failed;
    Pool *pool;
    size_t limit, size;  // of the text
    size_t cut, at;      // where the next piece begins, and where the text goes on
    size_t past;         // the bytes of the data that nobody needs any more
    FlowPiece piece[PIECES];
    int most, head, count;
    Buffer spare[PIECES];
    int spares;
};

static bool flow_step(void *context, int index, int slot)
{
    (void)index;
    (void)slot;
    FlowPiece *p = context;
    const FilterFlow *f = p->flow;
    if (f->kind == RUN_FILTER) {
        write_runs(f->data.data + p->from, p->text.data, p->text.data + p->size);
        p->text.len = p->size;
        return true;
    }
    if (!p->found) {
        p->from = find_empty(f->data, p->from, p->to, f->early);
        empty_words(&p->words, p->from, 0);
        p->found = true;
        if (p->from == p->to) return true;
    }
    return read_words(&p->words, f->data, f->early, p->to, p->kept + STEP, &p->text, p->text.cap);
}

// One step more. The words need their text in front of it.
static bool go_on(FilterFlow *f, FlowPiece *p, const Byte *text, size_t kept)
{
    const size_t room = kept + STEP + 2 * AHEAD;
    p->text = f->spares ? f->spare[--f->spares] : (Buffer){0};
    if (p->text.cap < room) {
        discard(&p->text);
        if (!reserve(&p->text, room, room)) return false;
    }
    if (kept) memcpy(p->text.data, text, kept);
    p->text.len = p->kept = kept;
    if (f->pool) submit(f->pool, &p->ticket, flow_step, p, 0, false);
    else p->ok = flow_step(p, 0, 0);
    return true;
}

// Without other threads there is one piece at a time.
static bool cut_piece(FilterFlow *f)
{
    FlowPiece *p = f->piece + (f->head + f->count) % PIECES;
    const Bytes src = f->data;
    if (f->cut_all || f->count == f->most) return false;
    p->flow = f;
    p->size = 0;
    if (f->kind == RUN_FILTER) {
        p->from = f->cut;
        pass_runs(src, src.len, STEP, &f->cut, &p->size);
        p->to = f->cut;
        f->cut_all = f->cut >= src.len || src.data[f->cut] == 128;
        f->failed = f->cut > src.len;
        if (f->failed || !p->size) return false;
    } else {
        // What has made one step so far.
        size_t n = f->size ? (size_t)((double)f->at / 8 * STEP / f->size) : MOST_CUT / 4;
        n = n < LEAST_CUT ? LEAST_CUT : n < MOST_CUT ? n : MOST_CUT;
        if (!f->count) f->cut = f->at;
        p->from = f->cut;
        f->cut += 8 * n;
        f->cut_all = f->cut / 8 + n > src.len;
        p->to = f->cut_all ? SIZE_MAX : f->cut;
        p->found = p->checked = !f->count;
        empty_words(&p->words, p->from, 0);
    }
    if (!go_on(f, p, NULL, 0)) {
        f->cut_all = f->failed = true;
        return false;
    }
    ++f->count;
    return true;
}

FilterFlow *filter_flow(Encoding kind, Bytes data, size_t limit, bool early_change, Pool *pool)
{
    FilterFlow *f = kind == RUN_FILTER || kind == LZW_FILTER ? mem_zero(1, sizeof *f) : NULL;
    if (!f) return NULL;
    f->kind = kind;
    f->data = data;
    f->limit = limit;
    f->early = early_change;
    f->pool = pool;
    f->most = pool ? pool_threads(pool) + 2 : 1;
    if (f->most > PIECES) f->most = PIECES;
    return f;
}

// The words of the first piece begin where the text goes on. False if they have to be read again.
static bool check_piece(FilterFlow *f, FlowPiece *p, bool *ok)
{
    p->checked = true;
    if (p->from == f->at) return true;
    empty_words(&p->words, f->at, 0);
    if (f->at < p->to) return false;
    // The piece before has gone on through all of this one.
    p->text.len = 0;
    return *ok = true;
}

bool filter_next(FilterFlow *f, Bytes *chunk, Buffer *memory)
{
    *chunk = (Bytes){0};
    while (!memory->data) {
        while (cut_piece(f)) {}
        if (f->over || !f->count)
            return !f->failed && (f->kind == RUN_FILTER || (f->over && padding(f->data, (f->at + 7) / 8)));
        FlowPiece *p = f->piece + f->head;
        Words *w = &p->words;
        bool more = false, ok = f->pool ? receive_ticket(f->pool, &p->ticket) : p->ok;
        if (f->kind == LZW_FILTER && !p->checked && !check_piece(f, p, &ok)) {
            filter_recycle(f, &p->text);
            if (!go_on(f, p, NULL, 0)) return false;
            continue;
        }
        *memory = p->text;
        *chunk = (Bytes){memory->data + p->kept, memory->len - p->kept};
        p->text = (Buffer){0};
        f->size += chunk->len;
        if (!ok || f->size > f->limit) return false;
        if (f->kind == LZW_FILTER) {
            f->at = w->bit;
            f->over = w->over;
            f->failed = f->failed || w->cut;
            more = !w->over && !(no_words(w) && w->bit >= p->to);
        }
        if (more) {
            const size_t first = w->first, end = w->next < CODES ? memory->len : w->place[CODES - 1] + w->size[CODES - 1];
            for (unsigned i = 258; i < w->next; ++i) w->place[i] -= first;
            w->prior -= first;
            w->first = 0;
            if (!go_on(f, p, memory->data + first, end - first)) return false;
        } else {
            const size_t done = f->kind == RUN_FILTER ? p->to : f->at / 8;
            if (done - f->past >= STEP / 4) {
                mem_past(f->data.data + f->past, done - f->past);
                f->past = done;
            }
            f->head = (f->head + 1) % PIECES;
            --f->count;
        }
        if (!chunk->len) filter_recycle(f, memory);
    }
    return true;
}

void filter_recycle(FilterFlow *f, Buffer *memory)
{
    if (!memory->data || f->spares == PIECES) discard(memory);
    else f->spare[f->spares++] = *memory;
    *memory = (Buffer){0};
}

static bool all_pieces(Encoding kind, Bytes src, Buffer *out, size_t limit, bool early, Pool *pool)
{
    const bool brief = pool_mine(pool) && begin_brief(pool);
    FilterFlow *f = filter_flow(kind, src, limit, early, brief ? pool : NULL);
    Buffer memory = {0};
    bool ok = f != NULL;
    for (Bytes chunk = {.len = 1}; ok && chunk.len;) {
        ok = filter_next(f, &chunk, &memory) && append(out, chunk.data, chunk.len, limit);
        filter_recycle(f, &memory);
    }
    filter_end(f);
    if (brief) (void)finish_stream(pool);
    return ok;
}

void filter_end(FilterFlow *f)
{
    if (!f) return;
    for (; f->pool && f->count; f->head = (f->head + 1) % PIECES, --f->count)
        (void)receive_ticket(f->pool, &f->piece[f->head].ticket);
    for (int i = 0; i < PIECES; ++i) discard(&f->piece[i].text);
    while (f->spares) discard(&f->spare[--f->spares]);
    mem_free(f);
}

bool tiff_rows(Buffer *data, size_t columns, size_t colors, unsigned bits)
{
    if (!columns || !colors || colors > 32 || columns > (1u << 28) || !bits || bits > 16 || (bits & (bits - 1)))
        return false;
    const size_t samples = columns * colors, stride = (samples * bits + 7) / 8;
    for (size_t y = 0; y < data->len; y += stride) {
        Byte *row = data->data + y;
        const size_t n = data->len - y < stride ? data->len - y : stride;
        if (bits == 8) {
            for (size_t i = colors; i < n; ++i) row[i] += row[i - colors];
        } else if (bits == 16) {
            for (size_t i = 2 * colors; i + 1 < n; i += 2) {
                size_t j = i - 2 * colors;
                unsigned v = (row[i] << 8) + row[i + 1] + (row[j] << 8) + row[j + 1];
                row[i] = (Byte)(v >> 8);
                row[i + 1] = (Byte)v;
            }
        } else {
            // Read the already reconstructed sample of this component.
            const unsigned mask = (1u << bits) - 1;
            const size_t end = n < stride ? 8 * n : samples * bits;
            for (size_t i = colors * bits; i < end; i += bits) {
                size_t j = i - colors * bits;
                unsigned l = 8 - bits - (i & 7), r = 8 - bits - (j & 7);
                unsigned v = ((row[i / 8] >> l) + (row[j / 8] >> r)) & mask;
                row[i / 8] = (Byte)((row[i / 8] & ~(mask << l)) | (v << l));
            }
        }
    }
    return true;
}
