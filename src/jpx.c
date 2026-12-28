// SPDX-License-Identifier: AGPL-3.0-or-later
// JPEG 2000, ISO/IEC 15444-1 (ITU-T T.800). Sections, tables and figures in the comments are
// those of the standard.
//
// The headers of all packets are read first and say where the bytes of each code block are.
// Then the code blocks are decoded, each by itself. The rows of the picture are made when they
// are asked for: they come out of the wavelets of all resolutions at once.
#include "jpx.h"
#include <string.h>
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
#include <immintrin.h>
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
#include <arm_neon.h>
#endif

#define INLINE static inline __attribute__((always_inline))

enum {
    MAX_PARTS = JPX_PARTS,
    MAX_HALVINGS = 32,
    MAX_PLANES = 30,
    MAX_SIDE = 1 << 28,
    MAX_CELLS = 1 << 24,
    MAX_SAMPLES = 1 << 29,
    MAX_SPACE = 384 << 20,
    MAX_ROWS = 256 << 20,
    MAX_READERS = 768 << 20,
    MAX_WORK = 1 << 26,
    MAX_ROW = 1 << 16  // also of columns: more than a picture of a PDF may have here
};

typedef struct {
    const Byte *p, *end;
} Input;

static inline size_t left(const Input *s) { return (size_t)(s->end - s->p); }

// Big endian. The caller knows that the n bytes are there.
static uint32_t get(Input *s, int n)
{
    uint32_t v = 0;
    while (n--) v = v << 8 | *s->p++;
    return v;
}

// ceil(a/2^n)
static inline int64_t halved(int64_t a, int n) { return (a + (INT64_C(1) << n) - 1) >> n; }

// How a component of a tile is coded: COD or COC, QCD or QCC, RGN.
typedef struct {
    Byte halvings;                // decomposition levels
    Byte cols, rows, style;       // of the code blocks, their size as exponents
    bool exact;                   // 5/3, not 9/7
    Byte cell[MAX_HALVINGS + 1];  // the precincts of each resolution, two exponents
    Byte guard, quantizing;
    uint16_t step[3 * MAX_HALVINGS + 1];  // exponent and mantissa for each subband
    Byte shift;                           // of the region of interest
    Byte coded, measured;                 // the rank of the marker that said so
} Coding;
enum { BYPASS = 1, RESET = 2, TERMINATE = 4, CAUSAL = 8, SYMBOLS = 32 };  // Table A.19
enum { MAIN_ALL = 1, MAIN_ONE, TILE_ALL, TILE_ONE };

// A.6.6, POC: the packets of some resolutions and components, in one order.
typedef struct {
    int order, level, levels, part, parts, layers;
} Volume;
typedef struct {
    int order, layers, volumes;
    bool mixed;
    Volume *volume;
} Sequence;

// Where the bytes of a code block are, packet by packet.
typedef struct Block Block;
typedef struct {
    const Byte *data;
    Block *block;
    uint32_t size, next, passes;
} Piece;
struct Block {
    void *samples;         // decoded, NULL if there are none
    uint32_t first, last;  // pieces, 0 for none
    uint32_t passes;
    float scale;       // what the samples are multiplied with for the 9/7 wavelets,
    int16_t by;        // and the same as by*2^up/32768
    Byte up, down;     // down: bits that the samples had no room for
    bool wide;         // samples of 32 bits, not 16
    Byte zeros, bits;  // empty bit planes; Lblock
    bool seen, cut;    // cut: some of its bytes are missing
};

// B.10.2. The value of a node is at least low.
typedef struct {
    uint16_t low;
    bool known;
} Node;
typedef struct {
    int layers;
    Node *tree[3];
} Cell;  // a precinct
typedef struct {
    int x0, y0, x1, y1;
    int left, top, cols, rows;  // code blocks, counted from the origin of the grid
    int wide, high;             // their size as exponents
    int planes, kind;
    float scale, most;  // most: the largest magnitude of its samples
    Block *block;
    Byte *used;  // whether a row of code blocks has any samples
} Band;
typedef struct {
    int x0, y0, x1, y1;
    int left, top, cols, rows, wide, high;  // the same for the precincts
    int bands;
    int finer;  // its wavelets work on so many times doubled samples
    bool wanted;
    Band band[3];
    Cell *cell;
} Level;
typedef struct {
    const Coding *c;
    int depth, dx, dy, levels, top;  // top: the level whose samples are shown
    bool any, narrow;                // any: not all is zero; narrow: 16 bits are enough for the wavelets
    Level *level;
} Plane;  // a component of a tile

typedef struct Span {
    struct Span *next;
    Input data;
} Span;
typedef struct {
    Coding *coding;
    Sequence sequence;
    bool begun, reordered;
    Span *body, **bodies, *head, **heads;
    int64_t x0, y0, x1, y1;
    Plane *plane;
} Tile;

typedef struct {
    Block *block;
    Band *band;
    Plane *plane;
    const Level *level;
    int w, h;
    uint32_t most;
    size_t at;
} Task;
typedef struct {
    int part;
    enum { INK, OPACITY, OTHER } role;
    Byte *values;
} Channel;
// Components whose rows are made together since Annex G mixes them, or one by itself.
typedef struct {
    int part, parts, wide;
    size_t size;
} Group;

typedef uint32_t State;
typedef struct {
    State next[94][2];  // Table C.2: after an MPS and after an LPS
    Byte zero[3][256];  // Table D.1: contexts 0 to 8
    Byte sign[256];     // Tables D.2 and D.3: contexts 9 to 13, and 128 if the sign is flipped
} Tables;

struct Jpx {
    Pool *pool;
    Arena arena;
    size_t space;
    int64_t work;                            // steps from packet to packet and from block to block, for files
                                             // that are made to have too many
    int64_t x0, y0, x1, y1, tx, ty, tw, th;  // A.5.1: the picture and the first tile
    int across, down, parts;
    struct {
        int depth, dx, dy, w, h, group;
        bool used, sign;
    } part[MAX_PARTS];
    Coding coding[MAX_PARTS];
    Sequence sequence;
    Input packed[256];  // PPM by index
    bool has_packed, raw, ycc;
    int level;
    Tile *tile;
    Piece *piece;
    uint32_t pieces, room;
    Tables tables;
    Task *task;
    int *batch, tasks, batches;  // tasks for one thread in one go
    Byte *samples;               // of all code blocks
    void **scratch;              // one for each thread
    size_t *scratch_size;
    Channel channel[MAX_PARTS];
    int channels;
    Group group[MAX_PARTS];
    int groups;
    size_t rows;  // the memory that a reader of rows needs
    JpxPicture picture;
    Byte *out;
    int strips, taken;
};
typedef struct Jpx Decoder;

// Zeros from the arena, within the limit.
static void *room(Decoder *d, size_t count, size_t size)
{
    if (!count) count = 1;
    if (count > d->space / size) return NULL;
    void *p = take(&d->arena, count, size);
    if (!p) return NULL;
    d->space -= count * size;
    return memset(p, 0, count * size);
}

// ---- Annex A: markers --------------------------------------------------------

enum {
    SOC = 0xff4f,
    CAP = 0xff50,
    SIZ = 0xff51,
    COD = 0xff52,
    COC = 0xff53,
    QCD = 0xff5c,
    QCC = 0xff5d,
    RGN = 0xff5e,
    POC = 0xff5f,
    PPM = 0xff60,
    PPT = 0xff61,
    SOT = 0xff90,
    SOD = 0xff93,
    EOC = 0xffd9
};

// A.5.1
static bool read_size(Decoder *d, Input *s)
{
    if (left(s) < 36) return false;
    if (get(s, 2) & 0x4000) return false;  // code blocks of part 15
    int64_t v[8];
    for (int i = 0; i < 8; ++i) v[i] = get(s, 4);
    d->parts = (int)get(s, 2);
    d->x1 = v[0];
    d->y1 = v[1];
    d->x0 = v[2];
    d->y0 = v[3];
    d->tw = v[4];
    d->th = v[5];
    d->tx = v[6];
    d->ty = v[7];
    if (!d->parts || d->parts > MAX_PARTS || left(s) < 3u * (unsigned)d->parts) return false;
    if (d->x1 > MAX_SIDE || d->y1 > MAX_SIDE || d->x0 >= d->x1 || d->y0 >= d->y1 || !d->tw || !d->th || d->tx > d->x0 ||
        d->ty > d->y0 || d->tx + d->tw <= d->x0 || d->ty + d->th <= d->y0)
        return false;
    for (int i = 0; i < d->parts; ++i) {
        unsigned depth = get(s, 1);
        d->part[i].sign = depth >> 7;
        d->part[i].depth = (int)(depth & 127) + 1;
        d->part[i].dx = (int)get(s, 1);
        d->part[i].dy = (int)get(s, 1);
        if (d->part[i].depth > 16 || !d->part[i].dx || !d->part[i].dy) return false;
    }
    int64_t across = (d->x1 - d->tx + d->tw - 1) / d->tw, down = (d->y1 - d->ty + d->th - 1) / d->th;
    if (across > 65535 || down > 65535 || across * down > 65535) return false;
    d->across = (int)across;
    d->down = (int)down;
    return true;
}

// Tables A.15 and A.20: what COD and COC have in common.
static bool read_blocks(Input *s, bool cells, Coding *c)
{
    if (left(s) < 5) return false;
    c->halvings = (Byte)get(s, 1);
    c->cols = (Byte)((get(s, 1) & 15) + 2);
    c->rows = (Byte)((get(s, 1) & 15) + 2);
    c->style = (Byte)get(s, 1);
    unsigned filter = get(s, 1);
    c->exact = filter == 1;
    if (c->halvings > MAX_HALVINGS || c->cols > 10 || c->rows > 10 || c->cols + c->rows > 12 || c->style > 63 ||
        filter > 1 || (cells && left(s) < c->halvings + 1u))
        return false;
    for (int i = 0; i <= c->halvings; ++i) {
        c->cell[i] = cells ? (Byte)get(s, 1) : 255;
        if (i && (!(c->cell[i] & 15) || !(c->cell[i] >> 4))) return false;
    }
    return true;
}

static bool which_part(const Decoder *d, Input *s, int *part)
{
    if (left(s) < 1) return false;
    *part = (int)get(s, 1);
    return *part < d->parts;
}

static void take_blocks(Coding *c, const Coding *from, int rank)
{
    if (rank < c->coded) return;
    c->halvings = from->halvings;
    c->cols = from->cols;
    c->rows = from->rows;
    c->style = from->style;
    c->exact = from->exact;
    memcpy(c->cell, from->cell, sizeof c->cell);
    c->coded = (Byte)rank;
}

static bool read_coding(Decoder *d, Input *s, Coding *all, Sequence *q, bool one, int rank)
{
    int from = 0, to = d->parts;
    if (one) {
        if (!which_part(d, s, &from)) return false;
        to = from + 1;
    }
    if (left(s) < 1) return false;
    unsigned style = get(s, 1);
    if (!one) {
        if (left(s) < 4) return false;
        q->order = (int)get(s, 1);
        q->layers = (int)get(s, 2);
        unsigned mixed = get(s, 1);
        q->mixed = mixed == 1;
        if (q->order > 4 || !q->layers || mixed > 1) return false;
    }
    Coding c;
    if (!read_blocks(s, style & 1, &c)) return false;
    for (int i = from; i < to; ++i) take_blocks(all + i, &c, rank);
    return true;
}

// A.6.4 and A.6.5
static bool read_steps(Decoder *d, Input *s, Coding *all, bool one, int rank)
{
    int from = 0, to = d->parts;
    if (one) {
        if (!which_part(d, s, &from)) return false;
        to = from + 1;
    }
    if (left(s) < 1) return false;
    unsigned style = get(s, 1);
    Coding c = {.guard = (Byte)(style >> 5), .quantizing = style & 31};
    if (c.quantizing > 2) return false;
    int size = c.quantizing ? 2 : 1, n = (int)(left(s) / (unsigned)size);
    if (!n) return false;
    if (n > 3 * MAX_HALVINGS + 1) n = 3 * MAX_HALVINGS + 1;
    for (int i = 0; i < n; ++i) c.step[i] = (uint16_t)(size == 1 ? get(s, 1) << 8 : get(s, 2));
    for (int i = from; i < to; ++i) {
        if (rank < all[i].measured) continue;
        all[i].guard = c.guard;
        all[i].quantizing = c.quantizing;
        memcpy(all[i].step, c.step, sizeof c.step);
        all[i].measured = (Byte)rank;
    }
    return true;
}

// A.6.3
static bool read_region(Decoder *d, Input *s, Coding *all)
{
    int part;
    if (!which_part(d, s, &part) || left(s) < 2 || get(s, 1)) return false;
    all[part].shift = (Byte)get(s, 1);
    return all[part].shift <= MAX_PLANES;
}

// A.6.6. What a tile says of it replaces what the main header says.
static bool read_order(Decoder *d, Input *s, Sequence *q, bool more)
{
    int n = (int)(left(s) / 7), before = more ? q->volumes : 0;
    if (!n || left(s) % 7) return false;
    Volume *v = room(d, (size_t)(before + n), sizeof *v);
    if (!v) return false;
    if (before) memcpy(v, q->volume, (size_t)before * sizeof *v);
    for (int i = before; i < before + n; ++i) {
        v[i].level = (int)get(s, 1);
        v[i].part = (int)get(s, 1);
        v[i].layers = (int)get(s, 2);
        v[i].levels = (int)get(s, 1);
        v[i].parts = (int)get(s, 1);
        v[i].order = (int)get(s, 1);
        if (!v[i].parts || v[i].parts > d->parts) v[i].parts = d->parts;
        if (v[i].order > 4) return false;
    }
    q->volume = v;
    q->volumes = before + n;
    return true;
}

// The marker segments of a header up to SOT or SOD. t is NULL in the main header.
static bool read_header(Decoder *d, Input *s, Tile *t, Input *packed)
{
    int all = t ? TILE_ALL : MAIN_ALL, one = t ? TILE_ONE : MAIN_ONE;
    for (;;) {
        if (left(s) < 2) return false;
        unsigned marker = get(s, 2);
        if (marker == (t ? SOD : SOT)) return true;
        if (marker < 0xff00) return false;
        if (marker >= 0xff30 && marker <= 0xff3f) continue;
        if (left(s) < 2) return false;
        size_t size = get(s, 2);
        if (size < 2 || size - 2 > left(s)) return false;
        Input m = {s->p, s->p + size - 2};
        s->p = m.end;
        Coding *c = t ? t->coding : d->coding;
        Sequence *q = t ? &t->sequence : &d->sequence;
        if (t && c == d->coding &&
            (marker == COD || marker == COC || marker == QCD || marker == QCC || marker == RGN)) {
            c = room(d, (size_t)d->parts, sizeof *c);
            if (!c) return false;
            memcpy(c, d->coding, (size_t)d->parts * sizeof *c);
            t->coding = c;
        }
        bool ok = true;
        switch (marker) {
        case COD:
        case COC: ok = read_coding(d, &m, c, q, marker == COC, marker == COC ? one : all); break;
        case QCD:
        case QCC: ok = read_steps(d, &m, c, marker == QCC, marker == QCC ? one : all); break;
        case RGN: ok = read_region(d, &m, c); break;
        case POC:
            ok = read_order(d, &m, q, t ? t->reordered : false);
            if (t) t->reordered = true;
            break;
        case PPM:
        case PPT:
            ok = (marker == PPM) == !t && left(&m) >= 1;
            if (ok) {
                unsigned i = get(&m, 1);
                packed[i] = m;
                if (!t) d->has_packed = true;
            }
            break;
        case CAP: ok = false; break;
        default: break;
        }
        if (!ok) return false;
    }
}

static bool join(Decoder *d, Span ***at, Input data)
{
    if (!left(&data)) return true;
    Span *s = room(d, 1, sizeof *s);
    if (!s) return false;
    s->data = data;
    **at = s;
    *at = &s->next;
    return true;
}

// A.4.2. Finds the bytes of all tiles. False only if there is nothing at all.
static bool read_tiles(Decoder *d, Input s)
{
    // The headers in PPM are one string of bytes, whatever segments it is cut into.
    Input whole = {0};
    if (d->has_packed) {
        size_t size = 0, at = 0;
        for (int i = 0; i < 256; ++i) size += left(d->packed + i);
        Byte *p = room(d, size, 1);
        if (!p) return false;
        for (int i = 0; i < 256; ++i) {
            size_t n = left(d->packed + i);
            if (n) memcpy(p + at, d->packed[i].p, n);
            at += n;
        }
        whole = (Input){p, p + size};
    }
    bool any = false;
    // The marker SOT itself has been read.
    while (left(&s) >= 10) {
        const Byte *start = s.p - 2;
        if (get(&s, 2) != 10) break;
        unsigned index = get(&s, 2);
        size_t size = get(&s, 4);
        s.p += 2;
        if (index >= (unsigned)(d->across * d->down)) break;
        Tile *t = d->tile + index;
        if (!t->begun) {
            t->begun = true;
            t->coding = d->coding;
            t->sequence = d->sequence;
            t->bodies = &t->body;
            t->heads = &t->head;
        }
        Input packed[256] = {{0}};
        if (!read_header(d, &s, t, packed)) break;
        const Byte *end = !size || size > (size_t)(s.end - start) ? s.end : start + size;
        if (end < s.p) break;
        if (!size && s.end - s.p >= 2 && s.end[-2] == 0xff && s.end[-1] == 0xd9) end -= 2;
        for (int i = 0; i < 256; ++i)
            if (!join(d, &t->heads, packed[i])) return any;
        if (d->has_packed) {
            size_t n = left(&whole) < 4 ? 0 : get(&whole, 4);
            if (n > left(&whole)) n = left(&whole);
            if (!join(d, &t->heads, (Input){whole.p, whole.p + n})) return any;
            whole.p += n;
        }
        if (!join(d, &t->bodies, (Input){s.p, end})) return any;
        any = true;
        s.p = end;
        if (left(&s) < 2 || get(&s, 2) != SOT) break;
    }
    return any;
}

// ---- Annex I: the file around the code stream ----------------------------------

typedef struct {
    Input code, colors, palette, map, roles;
} Boxes;

static void read_boxes(Input s, bool inside, Boxes *b)
{
    while (left(&s) >= 8 && !b->code.p) {
        uint64_t size = get(&s, 4), head = 8;
        uint32_t type = get(&s, 4);
        if (size == 1) {
            if (left(&s) < 8) return;
            size = get(&s, 4);
            size = size << 32 | get(&s, 4);
            head = 16;
        }
        if (size && size < head) return;
        size_t n = !size || size - head > left(&s) ? left(&s) : (size_t)(size - head);
        Input m = {s.p, s.p + n};
        s.p = m.end;
        Input *to = NULL;
        switch (type) {
        case 0x6a703268:
            if (!inside) read_boxes(m, true, b);
            break;  // jp2h
        case 0x6a703263:
            if (!inside) to = &b->code;
            break;  // jp2c
        case 0x636f6c72:
            if (inside) to = &b->colors;
            break;  // colr
        case 0x70636c72:
            if (inside) to = &b->palette;
            break;  // pclr
        case 0x636d6170:
            if (inside) to = &b->map;
            break;  // cmap
        case 0x63646566:
            if (inside) to = &b->roles;
            break;  // cdef
        default: break;
        }
        if (to && !to->p) *to = m;  // I.5.3.3: the first colour specification counts
    }
}

static Byte *scale(Decoder *d, int depth)
{
    Byte *values = room(d, (size_t)1 << depth, 1);
    int top = (1 << depth) - 1;
    for (int v = 0; values && v <= top; ++v)
        values[v] = (Byte)(depth > 8 ? v >> (depth - 8) : (v * 255 + top / 2) / top);
    return values;
}

// I.5.3.4 and I.5.3.5: a column of the palette for all values of a component.
static bool look_up(Decoder *d, const Boxes *b, unsigned part, unsigned column, Channel *c)
{
    Input s = b->palette;
    if (left(&s) < 3) return false;
    int entries = (int)get(&s, 2);
    unsigned columns = get(&s, 1);
    if (!entries || entries > 1024 || column >= columns || left(&s) < columns || s.p[column] >> 7) return false;
    size_t before = 0, row = 0;
    int depth = 0;
    for (unsigned i = 0; i < columns; ++i) {
        int bits = (int)(s.p[i] & 127) + 1;
        if (bits > 38) return false;
        if (i == column) {
            before = row;
            depth = bits;
        }
        row += (size_t)(bits + 7) / 8;
    }
    s.p += columns;
    if (left(&s) < row * (size_t)entries || depth > 16) return false;
    int top = 1 << d->part[part].depth;
    Byte *all = scale(d, depth);
    c->part = (int)part;
    c->values = room(d, (size_t)top, 1);
    if (!all || !c->values) return false;
    for (int v = 0; v < top; ++v) {
        Input at = {s.p + (size_t)(v < entries ? v : entries - 1) * row + before, s.end};
        unsigned value = get(&at, (depth + 7) / 8);
        c->values[v] = all[value >> depth ? (1u << depth) - 1 : value];
    }
    return true;
}

// I.5.3.3, and part 2 for the last three numbers. A profile says after 16 bytes what it is for.
static void read_space(Decoder *d, Input s)
{
    const bool number = left(&s) && *s.p == 1;
    if (left(&s) < (number ? 7 : 23)) return;
    s.p += number ? 3 : 19;
    const uint32_t v = get(&s, 4);
    if (!number) d->picture.own = v == 0x47524159 ? 1 : v == 0x52474220 ? 3 : v == 0x434d594b ? 4 : 0;
    else {
        d->picture.own = v == 17 ? 1 : v == 16 || v == 18 ? 3 : v == 12 ? 4 : 0;
        d->picture.foreign = v == 14 || v == 24;
        d->ycc = v == 18 && d->picture.inks >= 3;
    }
}

// Which component each channel of the picture is, and what stands for its values.
static bool set_channels(Decoder *d, const Boxes *b)
{
    Channel *c = d->channel;
    d->channels = d->parts;
    int columns = (int)(left(&b->map) / 4);
    if (!d->raw && b->palette.p && b->map.p) {
        Input s = b->map, t = b->palette;
        // About numbers with a sign and about channels beside those of the palette readers disagree.
        if (!columns || columns > MAX_PARTS || left(&t) < 3 + (size_t)columns || t.p[2] != columns) return false;
        d->channels = columns;
        for (int i = 0; i < columns; ++i) {
            unsigned part = get(&s, 2), type = get(&s, 1), column = get(&s, 1);
            if (part >= (unsigned)d->parts || type > 1 || d->part[part].sign) return false;
            if (type && !look_up(d, b, part, column, c + i)) return false;
            if (!type && t.p[3 + i] != d->part[part].depth - 1) return false;
            if (!type) c[i].part = (int)part;
        }
    } else
        for (int i = 0; i < d->parts; ++i) c[i].part = i;
    for (int i = 0; i < d->channels; ++i) {
        int depth = d->part[c[i].part].depth;
        d->part[c[i].part].used = true;
        if (depth > 8 && (d->raw || c[i].values)) return false;
        if (depth < 8 && !d->raw && !c[i].values && !(c[i].values = scale(d, depth))) return false;
    }
    // I.5.3.6: the colours in the order of their numbers, and behind them all others.
    int place[MAX_PARTS];
    for (int i = 0; i < d->channels; ++i) place[i] = i;
    Input s = b->roles;
    if (!d->raw && left(&s) >= 2) {
        unsigned n = get(&s, 2);
        while (n-- && left(&s) >= 6) {
            unsigned i = get(&s, 2), type = get(&s, 2), color = get(&s, 2);
            if (i >= (unsigned)d->channels) continue;
            if (type) c[i].role = type < 3 ? OPACITY : OTHER;
            else if (color && color <= (unsigned)d->channels) place[i] = (int)color - 1;
        }
    }
    Channel old[MAX_PARTS];
    memcpy(old, c, sizeof old);
    int n = 0;
    for (int k = 0; k < d->channels; ++k)
        for (int i = 0; i < d->channels; ++i)
            if (place[i] == k && old[i].role == INK) c[n++] = old[i];
    d->picture.inks = n;
    for (int role = OPACITY, at = n; role <= OTHER; ++role)
        for (int i = 0; i < d->channels; ++i)
            if (old[i].role == (unsigned)role) c[at++] = old[i];
    if (!d->raw) read_space(d, b->colors);
    return n > 0;
}

// ---- Annex B: tiles, resolutions, subbands, precincts and code blocks -----------

static inline bool empty(int x0, int y0, int x1, int y1) { return x0 >= x1 || y0 >= y1; }

// The rows of a picture have 16 steps for one of 8 bits, and 16 for each value of less bits.
// So many times a sample has to be doubled for that.
static int doublings(int depth) { return depth < 8 ? 4 : 12 - depth; }

// E.1: the step of a subband and the number of its bit planes.
static void set_scale(const Plane *p, int r, int kind, Band *b)
{
    const double k = 1.230174104914001 * 1.230174104914001;  // for HH, see Filter
    const Coding *c = p->c;
    int at = r ? 3 * (r - 1) + kind : 0, e, m = c->step[c->quantizing == 1 ? 0 : at] & 2047;
    e = c->step[c->quantizing == 1 ? 0 : at] >> 11;
    if (c->quantizing == 1 && r > 1) e = e > r - 1 ? e - (r - 1) : 0;
    b->planes = c->guard + e - 1;
    if (c->exact) return;
    // Half a step, since the code blocks give one bit more.
    double step = ldexp(1 + m / 2048., p->depth + (kind == 0 ? 0 : kind == 3 ? 2 : 1) - e + doublings(p->depth) - 1);
    b->scale = (float)(kind == 3 ? step / k : step);
}

static bool set_level(Decoder *d, const Plane *p, const int64_t at[4], int r)
{
    Level *l = p->level + r;
    int n = p->levels - 1 - r;
    l->x0 = (int)halved(at[0], n);
    l->y0 = (int)halved(at[1], n);
    l->x1 = (int)halved(at[2], n);
    l->y1 = (int)halved(at[3], n);
    l->wide = p->c->cell[r] & 15;
    l->high = p->c->cell[r] >> 4;
    l->bands = r ? 3 : 1;
    if (empty(l->x0, l->y0, l->x1, l->y1)) return true;
    l->left = l->x0 >> l->wide;
    l->top = l->y0 >> l->high;
    l->cols = (int)halved(l->x1, l->wide) - l->left;
    l->rows = (int)halved(l->y1, l->high) - l->top;
    if ((int64_t)l->cols * l->rows > MAX_CELLS) return false;
    for (int i = 0; i < l->bands; ++i) {
        Band *b = l->band + i;
        b->kind = r ? i + 1 : 0;  // LL, HL, LH, HH
        int k = r ? n + 1 : n;
        int64_t dx = b->kind & 1 ? INT64_C(1) << (k - 1) : 0, dy = b->kind & 2 ? INT64_C(1) << (k - 1) : 0;
        b->x0 = (int)halved(at[0] - dx, k);
        b->y0 = (int)halved(at[1] - dy, k);
        b->x1 = (int)halved(at[2] - dx, k);
        b->y1 = (int)halved(at[3] - dy, k);
        int wide = l->wide - (r > 0), high = l->high - (r > 0);
        b->wide = p->c->cols < wide ? p->c->cols : wide;
        b->high = p->c->rows < high ? p->c->rows : high;
        set_scale(p, r, b->kind, b);
        if (empty(b->x0, b->y0, b->x1, b->y1)) continue;
        b->left = b->x0 >> b->wide;
        b->top = b->y0 >> b->high;
        b->cols = (int)halved(b->x1, b->wide) - b->left;
        b->rows = (int)halved(b->y1, b->high) - b->top;
        b->used = room(d, (size_t)b->rows, 1);
        if (!b->used) return false;
    }
    return true;
}

static bool set_tile(Decoder *d, Tile *t, int index)
{
    int64_t x = d->tx + index % d->across * d->tw, y = d->ty + index / d->across * d->th;
    t->x0 = x > d->x0 ? x : d->x0;
    t->y0 = y > d->y0 ? y : d->y0;
    t->x1 = x + d->tw < d->x1 ? x + d->tw : d->x1;
    t->y1 = y + d->th < d->y1 ? y + d->th : d->y1;
    t->plane = room(d, (size_t)d->parts, sizeof *t->plane);
    if (!t->plane) return false;
    for (int i = 0; i < d->parts; ++i) {
        Plane *p = t->plane + i;
        p->c = t->coding + i;
        p->depth = d->part[i].depth;
        p->dx = d->part[i].dx;
        p->dy = d->part[i].dy;
        p->levels = p->c->halvings + 1;
        p->top = p->c->halvings - d->level;
        p->level = room(d, (size_t)p->levels, sizeof *p->level);
        if (!p->level) return false;
        const int64_t at[4] = {(t->x0 + p->dx - 1) / p->dx, (t->y0 + p->dy - 1) / p->dy, (t->x1 + p->dx - 1) / p->dx,
                               (t->y1 + p->dy - 1) / p->dy};
        for (int r = 0; r < p->levels; ++r)
            if (!set_level(d, p, at, r)) return false;
    }
    // Annex G mixes components of the same size and depth and with the same wavelets.
    if (!t->sequence.mixed) return true;
    if (d->parts < 3) return false;
    for (int i = 1; i < 3; ++i) {
        const Plane *p = t->plane, *q = t->plane + i;
        if (p->dx != q->dx || p->dy != q->dy || p->depth != q->depth || p->c->exact != q->c->exact) return false;
    }
    return true;
}

// ---- Annex B: packets --------------------------------------------------------

// Bits of a packet header. A byte behind 255 has only seven.
typedef struct {
    Input *s;
    unsigned byte, n;
    bool ended;
} Bits;

static inline unsigned bit(Bits *b)
{
    if (!b->n) {
        b->n = b->byte == 255 ? 7 : 8;
        if (b->s->p == b->s->end) {
            b->ended = true;
            b->byte = 0;
        } else b->byte = *b->s->p++;
    }
    return b->byte >> --b->n & 1;
}

static unsigned bits(Bits *b, int n)
{
    unsigned v = 0;
    while (n--) v = v << 1 | bit(b);
    return v;
}

// B.10.2. The leaf (x,y) of a tree of w by h leaves: whether its value is below limit.
static bool below(Bits *b, Node *tree, int w, int h, int x, int y, unsigned limit, unsigned *value)
{
    Node *node[32];
    int n = 0;
    for (;; tree += (size_t)w * h, w = (w + 1) >> 1, h = (h + 1) >> 1) {
        node[n] = tree + (size_t)(y >> n) * w + (x >> n);
        ++n;
        if (w == 1 && h == 1) break;
    }
    unsigned low = 0;
    while (n--) {
        Node *k = node[n];
        if (k->low < low) k->low = (uint16_t)low;
        while (!k->known && k->low < limit) {
            if (bit(b)) k->known = true;
            else ++k->low;
        }
        if (!k->known || k->low >= limit) return false;
        low = k->low;
    }
    *value = low;
    return true;
}

static size_t nodes(int w, int h)
{
    size_t n = 0;
    for (;; w = (w + 1) >> 1, h = (h + 1) >> 1) {
        n += (size_t)w * h;
        if (w == 1 && h == 1) return n;
    }
}

// Table B.4
static unsigned passes(Bits *b)
{
    if (!bit(b)) return 1;
    if (!bit(b)) return 2;
    unsigned n = bits(b, 2);
    if (n < 3) return 3 + n;
    n = bits(b, 5);
    if (n < 31) return 6 + n;
    return 37 + bits(b, 7);
}

// Table D.9: how many passes there are from this one to the end of its codeword segment.
static unsigned until_end(unsigned style, unsigned pass)
{
    if (style & TERMINATE) return 1;
    if (!(style & BYPASS)) return UINT32_MAX;
    return pass < 10 ? 10 - pass : pass % 3 == 1 ? 2 : 1;
}

typedef struct {
    Decoder *d;
    Tile *t;
    Span *body, *head;
    bool packed;
    int64_t need;  // packets that are still wanted
} Walk;

// The code blocks of a precinct in one subband, from the first on.
static bool cell_blocks(const Level *l, const Band *b, int cell, int *x, int *y, int *w, int *h)
{
    int half = l->bands == 3;
    int cx = l->left + cell % l->cols, cy = l->top + cell / l->cols;
    int sx = l->wide - half - b->wide, sy = l->high - half - b->high;
    int64_t x0 = (int64_t)cx << sx, y0 = (int64_t)cy << sy, x1 = (int64_t)(cx + 1) << sx, y1 = (int64_t)(cy + 1) << sy;
    if (x0 < b->left) x0 = b->left;
    if (y0 < b->top) y0 = b->top;
    if (x1 > b->left + b->cols) x1 = b->left + b->cols;
    if (y1 > b->top + b->rows) y1 = b->top + b->rows;
    *x = (int)(x0 - b->left);
    *y = (int)(y0 - b->top);
    *w = (int)(x1 - x0);
    *h = (int)(y1 - y0);
    return x0 < x1 && y0 < y1;
}

static bool add_piece(Decoder *d, Block *b, uint32_t size, unsigned count)
{
    if (d->pieces >= d->room) {
        uint32_t n = d->room ? 2 * d->room : 4096;
        if (n > 1u << 25) return false;
        Piece *p = mem_resize(d->piece, n, sizeof *p);
        if (!p) return false;
        d->piece = p;
        d->room = n;
    }
    d->piece[d->pieces++] = (Piece){.block = b, .size = size, .passes = count};
    return true;
}

static bool set_blocks(Decoder *d, Level *l)
{
    if (l->cell) return true;
    l->cell = room(d, (size_t)l->cols * l->rows, sizeof *l->cell);
    if (!l->cell) return false;
    for (int i = 0; i < l->bands; ++i) {
        Band *b = l->band + i;
        if (b->cols && !(b->block = room(d, (size_t)b->cols * b->rows, sizeof *b->block))) return false;
    }
    return true;
}

// B.10: the header of a packet. The pieces that it announces have no data yet.
static bool read_packet_header(Walk *w, const Coding *c, Level *l, int cell, int layer, Bits *s, uint64_t *skip)
{
    Decoder *d = w->d;
    if (!bit(s)) return !s->ended;
    for (int i = 0; i < l->bands; ++i) {
        Band *b = l->band + i;
        int x0, y0, cols, rows;
        if (!b->cols || !cell_blocks(l, b, cell, &x0, &y0, &cols, &rows)) continue;
        if ((d->work -= (int64_t)cols * rows) < 0) return false;
        Node **tree = &l->cell[cell].tree[i];
        size_t size = nodes(cols, rows);
        if (!*tree && !(*tree = room(d, 2 * size, sizeof **tree))) return false;
        for (int y = 0; y < rows; ++y)
            for (int x = 0; x < cols; ++x) {
                Block *k = b->block + (size_t)(y0 + y) * b->cols + x0 + x;
                unsigned value;
                if (!(k->seen ? bit(s) : below(s, *tree, cols, rows, x, y, (unsigned)layer + 1, &value))) continue;
                if (!k->seen) {
                    if (!below(s, *tree + size, cols, rows, x, y, 100, &value)) return false;
                    k->seen = true;
                    k->zeros = (Byte)value;
                    k->bits = 3;
                }
                unsigned count = passes(s), done = k->passes;
                while (bit(s))
                    if (++k->bits > 32) return false;
                while (count) {
                    unsigned n = until_end(c->style, done);
                    if (n > count) n = count;
                    int length = k->bits + 31 - __builtin_clz(n);
                    if (length > 32) return false;
                    uint32_t bytes = bits(s, length);
                    if (l->wanted ? !add_piece(d, k, bytes, n) : false) return false;
                    if (!l->wanted) *skip += bytes;
                    count -= n;
                    done += n;
                }
                if (!l->wanted) k->passes = done;
                if (s->ended) return false;
            }
    }
    return !s->ended;
}

static bool next_span(Span **s)
{
    while (*s && !left(&(*s)->data)) *s = (*s)->next;
    return *s != NULL;
}

static void skip_marker(Input *s, unsigned marker, size_t size)
{
    if (left(s) >= 2 && s->p[0] == 255 && s->p[1] == marker) s->p += left(s) < size ? left(s) : size;
}

// False at the end of the data, whether it is all of it or not.
static bool read_packet(Walk *w, const Coding *c, Level *l, int cell, int layer)
{
    Decoder *d = w->d;
    if (!set_blocks(d, l)) return false;
    bool any = next_span(&w->body);
    if (any) skip_marker(&w->body->data, 0x91, 6);  // SOP
    if (!(w->packed ? next_span(&w->head) : any && left(&w->body->data))) return false;
    Input *from = w->packed ? &w->head->data : &w->body->data;
    Bits s = {.s = from};
    uint32_t first = d->pieces;
    uint64_t skip = 0;
    if (!read_packet_header(w, c, l, cell, layer, &s, &skip)) {
        d->pieces = first;
        return false;
    }
    if (s.byte == 255 && from->p < from->end) ++from->p;
    skip_marker(from, 0x92, 2);  // EPH
    for (uint32_t i = first; i < d->pieces; ++i) {
        Piece *p = d->piece + i;
        Block *b = p->block;
        size_t have = p->size && next_span(&w->body) ? left(&w->body->data) : 0;
        bool cut = p->size > have;
        if (cut) {
            d->pieces = i + (have > 0);
            if (!have) return false;
            p->size = (uint32_t)have;
            b->cut = true;
        }
        if (p->size) {
            p->data = w->body->data.p;
            w->body->data.p += p->size;
        }
        if (b->last) d->piece[b->last].next = i;
        else b->first = i;
        b->last = i;
        b->passes += p->passes;
        if (cut) return false;
    }
    while (skip) {
        if (!next_span(&w->body)) return false;
        size_t n = left(&w->body->data);
        if (n > skip) n = (size_t)skip;
        w->body->data.p += n;
        skip -= n;
    }
    return true;
}

// Each packet comes once, in the first progression that names it. False when nothing is
// needed any more or nothing is left.
static bool visit(Walk *w, int part, int r, int cell, int layer)
{
    if (--w->d->work < 0) return false;
    Plane *p = w->t->plane + part;
    Level *l = p->level + r;
    if (l->cell && layer < l->cell[cell].layers) return true;
    if (!read_packet(w, p->c, l, cell, layer)) return false;
    l->cell[cell].layers = layer + 1;
    return !l->wanted || --w->need;
}

// B.12.1.3 to B.12.1.5: by the place where the precincts begin on the reference grid.
static bool walk_places(Walk *w, const Volume *v, int r0, int r1, int c0, int c1)
{
    const Tile *t = w->t;
    for (int64_t y = t->y0, down; y < t->y1; y = down) {
        down = t->y1;
        for (int64_t x = t->x0, right; x < t->x1; x = right) {
            right = t->x1;
            for (int c = c0; c < c1; ++c)
                for (int r = r0; r < r1 && r < t->plane[c].levels; ++r) {
                    const Plane *p = t->plane + c;
                    const Level *l = p->level + r;
                    int n = p->levels - 1 - r;
                    int64_t sx = (int64_t)p->dx << (n + l->wide), sy = (int64_t)p->dy << (n + l->high);
                    if ((x / sx + 1) * sx < right) right = (x / sx + 1) * sx;
                    if ((y / sy + 1) * sy < down) down = (y / sy + 1) * sy;
                    if (--w->d->work < 0) return false;
                    if (!l->cols || !l->rows ||
                        (y % sy && (y != t->y0 || !(((int64_t)l->y0 << n) & ((INT64_C(1) << (n + l->high)) - 1)))) ||
                        (x % sx && (x != t->x0 || !(((int64_t)l->x0 << n) & ((INT64_C(1) << (n + l->wide)) - 1)))))
                        continue;
                    int64_t px = (halved((x + p->dx - 1) / p->dx, n) >> l->wide) - l->left;
                    int64_t py = (halved((y + p->dy - 1) / p->dy, n) >> l->high) - l->top;
                    if (px < 0 || px >= l->cols || py < 0 || py >= l->rows) continue;
                    for (int k = 0; k < v->layers; ++k)
                        if (!visit(w, c, r, (int)(py * l->cols + px), k)) return false;
                }
        }
    }
    return true;
}

static bool walk_cells(Walk *w, const Volume *v, int r, int layer)
{
    for (int c = v->part; c < v->parts; ++c) {
        const Plane *p = w->t->plane + c;
        if (--w->d->work < 0) return false;
        if (r >= p->levels) continue;
        for (int k = 0, n = p->level[r].cols * p->level[r].rows; k < n; ++k)
            if (!visit(w, c, r, k, layer)) return false;
    }
    return true;
}

static bool walk(Walk *w, const Volume *v)
{
    int levels = 0;
    for (int c = v->part; c < v->parts; ++c)
        if (w->t->plane[c].levels > levels) levels = w->t->plane[c].levels;
    if (v->levels < levels) levels = v->levels;
    if (v->level >= levels) return true;
    switch (v->order) {
    case 0:  // LRCP
        for (int k = 0; k < v->layers; ++k)
            for (int r = v->level; r < levels; ++r)
                if (!walk_cells(w, v, r, k)) return false;
        return true;
    case 1:  // RLCP
        for (int r = v->level; r < levels; ++r)
            for (int k = 0; k < v->layers; ++k)
                if (!walk_cells(w, v, r, k)) return false;
        return true;
    case 2:  // RPCL
        for (int r = v->level; r < levels; ++r)
            if (!walk_places(w, v, r, r + 1, v->part, v->parts)) return false;
        return true;
    case 3: return walk_places(w, v, v->level, levels, v->part, v->parts);  // PCRL
    default:                                                                // CPRL
        for (int c = v->part; c < v->parts; ++c)
            if (!walk_places(w, v, v->level, levels, c, c + 1)) return false;
        return true;
    }
}

// The parts of a string of bytes as one.
static Span *whole_span(Decoder *d, Span *s)
{
    size_t size = 0;
    if (!s || !s->next) return s;
    for (const Span *k = s; k; k = k->next) size += left(&k->data);
    Span *all = room(d, 1, sizeof *all);
    Byte *p = room(d, size, 1);
    if (!all || !p) return NULL;
    all->data = (Input){p, p + size};
    for (; s; s = s->next) {
        memcpy(p, s->data.p, left(&s->data));
        p += left(&s->data);
    }
    return all;
}

// Whether the first three components of a tile are mixed into one that is shown.
static bool mixes(const Decoder *d, const Tile *t)
{ return t->sequence.mixed && (d->part[0].used || d->part[1].used || d->part[2].used); }

// The packets of a tile as far as they are wanted and there.
static void read_packets(Decoder *d, Tile *t)
{
    Sequence *q = &t->sequence;
    Walk w = {.d = d, .t = t, .body = t->body, .head = whole_span(d, t->head), .packed = t->head != NULL};
    bool mixed = mixes(d, t);
    for (int i = 0; i < d->parts; ++i) {
        Plane *p = t->plane + i;
        bool wanted = d->part[i].used || (mixed && i < 3);
        for (int r = 0; r <= p->top; ++r) {
            Level *l = p->level + r;
            l->wanted = wanted;
            if (wanted) w.need += (int64_t)l->cols * l->rows * q->layers;
        }
    }
    if (!w.need) return;
    Volume all = {.order = q->order, .levels = MAX_HALVINGS + 1, .parts = d->parts, .layers = q->layers};
    if (!q->volumes) (void)walk(&w, &all);
    for (int i = 0; i < q->volumes; ++i) {
        Volume v = q->volume[i];
        if (v.layers > q->layers) v.layers = q->layers;
        if (!walk(&w, &v)) break;
    }
}

// ---- Annexes C and D: code blocks ---------------------------------------------

// The code C and the interval A of Annex C, with 16 bits at the top of 64 so that further bits
// of the code fit below. An MPS that needs no renormalization takes the same amount off both.
// So only d is kept up to date, the smaller one of C and A-0x8000, and both others without it:
// one subtraction and one test for the usual decision (Taubman and Marcellin, "JPEG2000",
// section 12.1, have this trick).
typedef struct {
    uint64_t a, c, d;
    int left;  // bits of the code below the top 16
    int past;  // bits made up behind the end
    const Byte *p;
} Arithmetic;

#define TOP (UINT64_C(1) << 63)

// C.3.4. Behind the end of a segment there are two bytes of 255, which look like a marker.
static void refill(Arithmetic *m, uint64_t *c)
{
    do {
        if (*m->p != 255) {
            *c += (uint64_t)*++m->p << (40 - m->left);
            m->left += 8;
        } else if (m->p[1] < 0x90) {
            *c += (uint64_t)*++m->p << (41 - m->left);
            m->left += 7;
        } else {
            *c += UINT64_C(255) << (40 - m->left);
            m->left += 8;
            m->past += 8;
        }
    } while (m->left <= 40);
}

INLINE void settle(Arithmetic *m, uint64_t a, uint64_t c)
{
    m->d = c < a - TOP ? c : a - TOP;
    m->a = a - m->d;
    m->c = c - m->d;
}

static Arithmetic arithmetic(const Byte *p)
{
    Arithmetic m = {.p = p, .left = -7};  // C.3.5
    uint64_t c = (uint64_t)*p << 55;
    refill(&m, &c);
    settle(&m, TOP, c);
    return m;
}

// Qe in the lower half of a state, above it 2*I+MPS.
INLINE unsigned decide(Arithmetic *m, const Tables *t, State *cx)
{
    State s = *cx;
    uint64_t q = (uint64_t)s << 48;
    m->d -= q;
    if ((int64_t)m->d >= 0) return s >> 16 & 1;
    // Figures C.16 and C.17, both ways at once
    uint64_t a = m->a + m->d, c = m->c + m->d;
    bool low = c + q < q, lps = low != (a < q);
    if (low) {
        a = q;
        c += q;
    }
    *cx = t->next[s >> 16][lps];
    int n = __builtin_clzll(a);
    a <<= n;
    c <<= n;
    m->left -= n;
    if (m->left < 0) refill(m, &c);
    settle(m, a, c);
    return (s >> 16 & 1) ^ lps;
}

// Table C.2: Qe, NMPS, NLPS, SWITCH
static const uint16_t estimates[47][4] = {
    {0x5601, 1, 1, 1},   {0x3401, 2, 6, 0},   {0x1801, 3, 9, 0},   {0x0ac1, 4, 12, 0},  {0x0521, 5, 29, 0},
    {0x0221, 38, 33, 0}, {0x5601, 7, 6, 1},   {0x5401, 8, 14, 0},  {0x4801, 9, 14, 0},  {0x3801, 10, 14, 0},
    {0x3001, 11, 17, 0}, {0x2401, 12, 18, 0}, {0x1c01, 13, 20, 0}, {0x1601, 29, 21, 0}, {0x5601, 15, 14, 1},
    {0x5401, 16, 14, 0}, {0x5101, 17, 15, 0}, {0x4801, 18, 16, 0}, {0x3801, 19, 17, 0}, {0x3401, 20, 18, 0},
    {0x3001, 21, 19, 0}, {0x2801, 22, 19, 0}, {0x2401, 23, 20, 0}, {0x2201, 24, 21, 0}, {0x1c01, 25, 22, 0},
    {0x1801, 26, 23, 0}, {0x1601, 27, 24, 0}, {0x1401, 28, 25, 0}, {0x1201, 29, 26, 0}, {0x1101, 30, 27, 0},
    {0x0ac1, 31, 28, 0}, {0x09c1, 32, 29, 0}, {0x08a1, 33, 30, 0}, {0x0521, 34, 31, 0}, {0x0441, 35, 32, 0},
    {0x02a1, 36, 33, 0}, {0x0221, 37, 34, 0}, {0x0141, 38, 35, 0}, {0x0111, 39, 36, 0}, {0x0085, 40, 37, 0},
    {0x0049, 41, 38, 0}, {0x0025, 42, 39, 0}, {0x0015, 43, 40, 0}, {0x0009, 44, 41, 0}, {0x0005, 45, 42, 0},
    {0x0001, 45, 43, 0}, {0x5601, 46, 46, 0}};

static State state(int i, int mps) { return (State)(2 * i + mps) << 16 | estimates[i][0]; }

// What a sample knows of its neighbours: which are significant, and which of the nearest four
// are negative, four bits above.
enum { NW = 1, NE = 2, SW = 4, SE = 8, N = 16, S = 32, W = 64, E = 128 };

static void set_tables(Tables *t)
{
    for (int i = 0; i < 47; ++i)
        for (int mps = 0; mps < 2; ++mps) {
            t->next[2 * i + mps][0] = state(estimates[i][1], mps);
            t->next[2 * i + mps][1] = state(estimates[i][2], mps ^ estimates[i][3]);
        }
    for (int f = 0; f < 256; ++f) {
        int v = !!(f & N) + !!(f & S), h = !!(f & W) + !!(f & E), o = !!(f & NW) + !!(f & NE) + !!(f & SW) + !!(f & SE);
        for (int k = 0; k < 2; ++k, v ^= h, h ^= v, v ^= h)  // LL and LH, then HL
            t->zero[k][f] = (Byte)(h == 2 ? 8 : h ? v ? 7 : o ? 6 : 5 : v ? 2 + v : o > 1 ? 2 : o);
        int hv = h + v > 2 ? 2 : h + v;
        t->zero[2][f] = (Byte)(o > 2 ? 8 : o == 2 ? 6 + (hv > 0) : o ? 3 + hv : hv);
        // The same nearest four again with their signs
        int s[4];
        for (int i = 0; i < 4; ++i) s[i] = f >> i & 1 ? f >> (4 + i) & 1 ? -1 : 1 : 0;
        v = s[0] + s[1];
        h = s[2] + s[3];
        v = (v > 0) - (v < 0);
        h = (h > 0) - (h < 0);
        bool flip = h < 0 || (!h && v < 0);
        if (flip) {
            h = -h;
            v = -v;
        }
        t->sign[f] = (Byte)((h ? 12 + v : 9 + v) | flip << 7);
    }
}

enum { FIRST = 14, RUN = 17, UNIFORM = 18, CONTEXTS = 19 };

// A code block at work. Its samples stand in the order in which they are visited: columns of
// four, stripe by stripe. Around the block there is room for neighbours. A word of the maps has
// the samples of 16 columns, so that the next one to visit is its lowest bit.
enum { MAX_FLAGS = 16512, MAX_WORDS = 1040 };
typedef struct {
    const Tables *tables;
    const Byte *zero;
    int stripes, words, line, pitch;  // line: samples from a stripe to the next; pitch: words
    uint64_t last_column, last_row;   // the part of the last words that belongs to the block
    bool causal, wide;
    State cx[CONTEXTS];
    Arithmetic m;
    uint64_t significant[MAX_WORDS], visited[MAX_WORDS], refined[MAX_WORDS], none[MAX_WORDS];
    uint16_t flags[MAX_FLAGS];
    union {
        uint16_t half[MAX_FLAGS];
        uint32_t full[MAX_FLAGS];
    } value;
} Coder;

#define COLUMNS UINT64_C(0x1111111111111111)

// A map and what is above and below, before the neighbours to the left and to the right.
INLINE uint64_t spread(uint64_t m, uint64_t up, uint64_t down)
{ return m | (m & ~(COLUMNS << 3)) << 1 | (m & ~COLUMNS) >> 1 | (up >> 3 & COLUMNS) | (down & COLUMNS) << 3; }

INLINE uint64_t inside(const Coder *t, int y, int i)
{ return (y == t->stripes - 1 ? t->last_row : ~UINT64_C(0)) & (i == t->words - 1 ? t->last_column : ~UINT64_C(0)); }

// Bits as they are in the bypass mode (D.6). The state is that of the arithmetic decoder: c has
// the byte at work and left the number of its bits.
INLINE unsigned plain_bit(Arithmetic *m)
{
    if (!m->left) {
        bool full = m->c == 255;
        if (full && *m->p > 0x8f) {
            m->left = 8;
            m->past += 8;
        } else {
            m->c = *m->p++;
            m->left = full ? 7 : 8;
        }
    }
    return m->c >> --m->left & 1;
}

// The sign of a sample that has become significant (D.3.2), and what its neighbours learn.
// value: the bit, and one half of it since the lower bits are not known yet.
INLINE void grow(Coder *t, Arithmetic *m, bool wide, bool raw, size_t at, int j, int plane)
{
    uint16_t *f = t->flags + at;
    unsigned negative;
    if (raw) negative = plain_bit(m);
    else {
        unsigned k = t->tables->sign[*f >> 4 & 255];
        negative = decide(m, t->tables, t->cx + (k & 31)) ^ k >> 7;
    }
    if (wide) t->value.full[at] = 3u << plane | negative << 31;
    else t->value.half[at] = (uint16_t)(3u << plane | negative << 15);
    unsigned near = 1 + 16 * negative;
    if (j || !t->causal) {
        uint16_t *up = f - (j ? 1 : t->line - 3);
        up[-4] |= SE;
        up[0] |= (uint16_t)(S * near);
        up[4] |= SW;
    }
    f[-4] |= (uint16_t)(E * near);
    f[4] |= (uint16_t)(W * near);
    uint16_t *down = f + (j < 3 ? 1 : t->line - 3);
    down[-4] |= NE;
    down[0] |= (uint16_t)(N * near);
    down[4] |= NW;
}

// The neighbours that come later in the same stripe, for each row of it.
static const uint64_t later[4] = {0x32, 0x3a, 0x3a, 0x18};

// D.3.1: samples next to significant ones.
INLINE void significance(Coder *t, int plane, bool wide, bool raw)
{
    Arithmetic m = t->m;
    for (int y = 0; y < t->stripes; ++y) {
        uint64_t *now = t->significant + (size_t)(y + 1) * t->pitch + 1,
                 *seen = t->visited + (size_t)(y + 1) * t->pitch + 1;
        const uint64_t *up = now - t->pitch, *down = t->causal ? t->none + 1 : now + t->pitch;
        size_t at = (size_t)(y + 1) * t->line + 4;
        uint64_t before = 0, here = spread(now[0], up[0], down[0]);
        for (int i = 0; i < t->words; ++i, at += 64) {
            uint64_t is = now[i], ahead = spread(now[i + 1], up[i + 1], down[i + 1]), done = 0;
            uint64_t open = ~is & inside(t, y, i);
            uint64_t next = (here | here << 4 | before >> 60 | here >> 4 | ahead << 60) & open;
            while (next) {
                int k = __builtin_ctzll(next);
                uint64_t bit = next & -next;
                next ^= bit;
                done |= bit;
                unsigned on = raw ? plain_bit(&m) : decide(&m, t->tables, t->cx + t->zero[t->flags[at + k] & 255]);
                if (!on) continue;
                grow(t, &m, wide, raw, at + k, k & 3, plane);
                is |= bit;
                next |= later[k & 3] << k & open;
            }
            now[i] = is;
            seen[i] = done;
            before = spread(is, up[i], down[i]);
            here = ahead;
        }
    }
    t->m = m;
}

// D.3.3: one more bit of the samples that were significant before this bit plane.
INLINE void refinement(Coder *t, int plane, bool wide, bool raw)
{
    Arithmetic m = t->m;
    for (int y = 0; y < t->stripes; ++y) {
        size_t row = (size_t)(y + 1) * t->pitch + 1, at = (size_t)(y + 1) * t->line + 4;
        for (int i = 0; i < t->words; ++i, at += 64) {
            uint64_t next = t->significant[row + i] & ~t->visited[row + i], old = t->refined[row + i];
            t->refined[row + i] |= next;
            while (next) {
                int k = __builtin_ctzll(next);
                next &= next - 1;
                unsigned on;
                if (raw) on = plain_bit(&m);
                else {
                    int cx = old >> k & 1 ? FIRST + 2 : FIRST + ((t->flags[at + k] & 255) != 0);
                    on = decide(&m, t->tables, t->cx + cx);
                }
                // The half that stood for this bit goes, and one for the next comes.
                if (wide) t->value.full[at + k] += (on << 1 << plane) - (1u << plane);
                else t->value.half[at + k] = (uint16_t)(t->value.half[at + k] + (on << 1 << plane) - (1u << plane));
            }
        }
    }
    t->m = m;
}

// D.3.4: all others. Columns of four without a significant neighbour share one decision.
INLINE void cleanup(Coder *t, int plane, bool wide)
{
    Arithmetic m = t->m;
    for (int y = 0; y < t->stripes; ++y) {
        uint64_t *now = t->significant + (size_t)(y + 1) * t->pitch + 1,
                 *seen = t->visited + (size_t)(y + 1) * t->pitch + 1;
        const uint64_t *up = now - t->pitch, *down = t->causal ? t->none + 1 : now + t->pitch;
        size_t at = (size_t)(y + 1) * t->line + 4;
        uint64_t before = 0, here = spread(now[0], up[0], down[0]);
        bool full = y < t->stripes - 1 || t->last_row == ~UINT64_C(0);
        for (int i = 0; i < t->words; ++i, at += 64) {
            uint64_t is = now[i], ahead = spread(now[i + 1], up[i + 1], down[i + 1]);
            uint64_t next = inside(t, y, i) & ~(is | seen[i]);
            uint64_t busy = here | here << 4 | before >> 60 | here >> 4 | ahead << 60 | seen[i];
            busy |= busy >> 1;
            uint64_t quiet = full ? ~(busy | busy >> 2) & next & COLUMNS : 0;
            while (next) {
                int k = __builtin_ctzll(next);
                if (quiet >> k & 1) {
                    // As many such columns at once as the interval has room for
                    uint64_t others = ~(quiet >> k) & COLUMNS;
                    int n = others ? __builtin_ctzll(others) >> 2 : 16;
                    State s = t->cx[RUN];
                    if (!(s >> 16 & 1) && m.d >> 48 >= (s & 0xffff) * (unsigned)n) {
                        m.d -= (uint64_t)((s & 0xffff) * (unsigned)n) << 48;
                        next &= ~((n == 16 ? ~UINT64_C(0) : (UINT64_C(1) << 4 * n) - 1) << k);
                        continue;
                    }
                    if (!decide(&m, t->tables, t->cx + RUN)) {
                        next &= ~(UINT64_C(15) << k);
                        continue;
                    }
                    int j = (int)decide(&m, t->tables, t->cx + UNIFORM) << 1;
                    j |= (int)decide(&m, t->tables, t->cx + UNIFORM);
                    grow(t, &m, wide, false, at + k + j, j, plane);
                    is |= UINT64_C(1) << (k + j);
                    next &= ~(((UINT64_C(2) << j) - 1) << k);
                    quiet &= ~(UINT64_C(0x11) << k);
                    continue;
                }
                next &= next - 1;
                if (!decide(&m, t->tables, t->cx + t->zero[t->flags[at + k] & 255])) continue;
                grow(t, &m, wide, false, at + k, k & 3, plane);
                is |= UINT64_C(1) << k;
                quiet &= ~(UINT64_C(16) << (k & ~3));
            }
            now[i] = is;
            before = spread(is, up[i], down[i]);
            here = ahead;
        }
    }
    t->m = m;
}

enum { SIGNIFICANCE, REFINEMENT, CLEANUP };

static void one_pass(Coder *t, int kind, int plane, bool raw)
{
    if (kind == CLEANUP) {
        if (t->wide) cleanup(t, plane, true);
        else cleanup(t, plane, false);
    } else if (kind == REFINEMENT) {
        if (t->wide || raw) refinement(t, plane, t->wide, raw);
        else refinement(t, plane, false, false);
    } else if (t->wide || raw) significance(t, plane, t->wide, raw);
    else significance(t, plane, false, false);
}

static void reset_contexts(Coder *t)
{
    for (int i = 0; i < CONTEXTS; ++i) t->cx[i] = state(i == RUN ? 3 : i == UNIFORM ? 46 : i ? 0 : 4, 0);
}

static void set_coder(Coder *t, const Task *k)
{
    t->stripes = (k->h + 3) >> 2;
    t->words = (k->w + 15) >> 4;
    t->line = 4 * (k->w + 2);
    t->pitch = t->words + 2;
    t->last_column = k->w & 15 ? (UINT64_C(1) << 4 * (k->w & 15)) - 1 : ~UINT64_C(0);
    t->last_row = k->h & 3 ? COLUMNS * ((1u << (k->h & 3)) - 1) : ~UINT64_C(0);
    t->causal = k->plane->c->style & CAUSAL;
    t->zero = t->tables->zero[k->band->kind == 3 ? 2 : k->band->kind == 1];
    size_t words = (size_t)(t->stripes + 2) * t->pitch, flags = (size_t)(t->stripes + 2) * t->line;
    memset(t->significant, 0, words * sizeof *t->significant);
    memset(t->visited, 0, words * sizeof *t->visited);
    memset(t->refined, 0, words * sizeof *t->refined);
    memset(t->none, 0, (size_t)t->pitch * sizeof *t->none);
    memset(t->flags, 0, flags * sizeof *t->flags);
    if (t->wide) memset(t->value.full, 0, flags * sizeof *t->value.full);
    else memset(t->value.half, 0, flags * sizeof *t->value.half);
    reset_contexts(t);
}

// The bits of a coefficient as the wavelets take them (E.1, H.1), and its sign on top. Those of
// the 5/3 wavelets are whole, the others have half of their last bit in one bit more.
INLINE uint32_t coefficient(const Coder *t, const Task *k, size_t at, bool wide, bool exact, int shift)
{
    uint32_t v = wide ? t->value.full[at] : (t->value.half[at] & 0x7fffu) | (uint32_t)(t->value.half[at] >> 15) << 31;
    uint32_t size = v & 0x7fffffff;
    (void)k;
    if (shift && size >> 1 >> shift) size = size >> shift | 1;
    return size >> exact | (v & 0x80000000);
}

INLINE uint32_t largest(const Coder *t, const Task *k, bool wide, bool exact, int shift)
{
    uint32_t most = 0;
    for (int y = 0; y < k->h; ++y) {
        size_t at = (size_t)((y >> 2) + 1) * t->line + 4 + (y & 3);
        for (int x = 0; x < k->w; ++x) {
            uint32_t v = coefficient(t, k, at + 4 * (size_t)x, wide, exact, shift) & 0x7fffffff;
            most = v > most ? v : most;
        }
    }
    return most;
}

// Samples in rows, as whole numbers. down: bits that do not fit.
INLINE void unpack(const Coder *t, const Task *k, bool wide, bool exact, int shift, int down, void *out, bool full)
{
    for (int y = 0; y < k->h; ++y) {
        size_t at = (size_t)((y >> 2) + 1) * t->line + 4 + (y & 3);
        int16_t *half = (int16_t *)out + (size_t)y * k->w;
        int32_t *whole = (int32_t *)out + (size_t)y * k->w;
        for (int x = 0; x < k->w; ++x) {
            uint32_t v = coefficient(t, k, at + 4 * (size_t)x, wide, exact, shift);
            int32_t size = (int32_t)((v & 0x7fffffff) >> down), sign = -(int32_t)(v >> 31);
            if (full) whole[x] = (size ^ sign) - sign;
            else half[x] = (int16_t)((size ^ sign) - sign);
        }
    }
}

static void put_block(const Coder *t, Task *k, Byte *out)
{
    Block *b = k->block;
    bool exact = k->plane->c->exact;
    int down = 0, shift = k->plane->c->shift;
    if (!t->wide && !shift) {
        k->most = exact ? largest(t, k, false, true, 0) : largest(t, k, false, false, 0);
        if (exact) unpack(t, k, false, true, 0, 0, out, false);
        else unpack(t, k, false, false, 0, 0, out, false);
    } else {
        k->most = largest(t, k, t->wide, exact, shift);
        b->wide = exact && k->most > INT16_MAX;
        while (!exact && k->most >> down > INT16_MAX) ++down;
        unpack(t, k, t->wide, exact, shift, down, out, b->wide);
    }
    b->down = (Byte)down;
}

typedef struct {
    Coder coder;
    Byte data[];
} Desk;

// The scratch of a thread.
static void *desk(Decoder *d, int slot, size_t size)
{
    if (d->scratch_size[slot] < size) {
        mem_free(d->scratch[slot]);
        d->scratch_size[slot] = 0;
        d->scratch[slot] = mem_new(size, 1);
        if (!d->scratch[slot]) return NULL;
        d->scratch_size[slot] = size;
    }
    return d->scratch[slot];
}

static bool decode_block(Decoder *d, Task *k, int slot)
{
    Block *b = k->block;
    size_t total = 0;
    for (uint32_t i = b->first; i; i = d->piece[i].next) total += d->piece[i].size;
    Desk *desk_ = desk(d, slot, sizeof(Desk) + total + 4);
    if (!desk_) return false;
    Coder *t = &desk_->coder;
    Byte *data = desk_->data;
    int plane = k->band->planes + k->plane->c->shift - b->zeros - 1;
    unsigned style = k->plane->c->style, limit = b->passes;
    t->tables = &d->tables;
    t->wide = plane > 13;
    set_coder(t, k);
    if (limit > 3u * (unsigned)plane + 1) limit = 3u * (unsigned)plane + 1;
    uint32_t piece = b->first;
    for (unsigned pass = 0; pass < limit;) {
        // The bytes of one codeword segment
        unsigned n = until_end(style, pass), have = 0;
        size_t size = 0;
        for (; piece && have < n; piece = d->piece[piece].next) {
            const Piece *p = d->piece + piece;
            if (p->size) memcpy(data + size, p->data, p->size);
            size += p->size;
            have += p->passes;
        }
        if (!have) break;
        data[size] = data[size + 1] = data[size + 2] = 255;
        bool raw = style & BYPASS && pass >= 10 && pass % 3 != 0;
        if (raw) t->m = (Arithmetic){.p = data};
        else t->m = arithmetic(data);
        for (unsigned i = 0; i < have && pass < limit; ++i, ++pass) {
            int kind = (int)((pass + 2) % 3);
            one_pass(t, kind, plane - (int)((pass + 2) / 3), raw);
            if (style & SYMBOLS && kind == CLEANUP)  // D.5
                for (int j = 0; j < 4; ++j) (void)decide(&t->m, t->tables, t->cx + UNIFORM);
            if (style & RESET) reset_contexts(t);
            // Nothing more to learn from bits that are made up
            if (t->m.past > t->m.left + (b->cut ? 0 : 64)) limit = 0;
        }
    }
    b->samples = d->samples + k->at;
    put_block(t, k, b->samples);
    return true;
}

static bool decode_batch(void *arg, int index, int slot)
{
    Decoder *d = arg;
    for (int i = d->batch[index]; i < d->batch[index + 1]; ++i)
        if (!decode_block(d, d->task + i, slot)) return false;
    return true;
}

// ---- Annex F: wavelets --------------------------------------------------------

// Vectors of whole numbers with 16 bits. Sums stop at the ends of their range.
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
#define LANES 16
typedef int16_t Shorts __attribute__((vector_size(32)));
typedef int16_t LooseShorts __attribute__((vector_size(32), aligned(2), may_alias));
typedef uint16_t Marks __attribute__((vector_size(32)));
INLINE Shorts plus(Shorts a, Shorts b) { return (Shorts)_mm256_adds_epi16((__m256i)a, (__m256i)b); }
INLINE Shorts minus(Shorts a, Shorts b) { return (Shorts)_mm256_subs_epi16((__m256i)a, (__m256i)b); }
INLINE Shorts lower(Shorts a, Shorts b) { return (Shorts)_mm256_min_epi16((__m256i)a, (__m256i)b); }
INLINE Shorts higher(Shorts a, Shorts b) { return (Shorts)_mm256_max_epi16((__m256i)a, (__m256i)b); }
// a*k/32768, rounded
INLINE Shorts scaled(Shorts a, int k) { return (Shorts)_mm256_mulhrs_epi16((__m256i)a, _mm256_set1_epi16((short)k)); }
INLINE void weave_shorts(int16_t *q, Shorts a, Shorts b)
{
    __m256i u = _mm256_unpacklo_epi16((__m256i)a, (__m256i)b), v = _mm256_unpackhi_epi16((__m256i)a, (__m256i)b);
    _mm256_storeu_si256((__m256i *)q, _mm256_permute2x128_si256(u, v, 0x20));
    _mm256_storeu_si256((__m256i *)(q + 16), _mm256_permute2x128_si256(u, v, 0x31));
}
#else
#define LANES 8
typedef int16_t Shorts __attribute__((vector_size(16)));
typedef int16_t LooseShorts __attribute__((vector_size(16), aligned(2), may_alias));
typedef uint16_t Marks __attribute__((vector_size(16)));
#if defined(__aarch64__) && !defined(EMIPDF_SCALAR)
INLINE Shorts plus(Shorts a, Shorts b) { return (Shorts)vqaddq_s16((int16x8_t)a, (int16x8_t)b); }
INLINE Shorts minus(Shorts a, Shorts b) { return (Shorts)vqsubq_s16((int16x8_t)a, (int16x8_t)b); }
INLINE Shorts lower(Shorts a, Shorts b) { return (Shorts)vminq_s16((int16x8_t)a, (int16x8_t)b); }
INLINE Shorts higher(Shorts a, Shorts b) { return (Shorts)vmaxq_s16((int16x8_t)a, (int16x8_t)b); }
INLINE Shorts scaled(Shorts a, int k) { return (Shorts)vqrdmulhq_n_s16((int16x8_t)a, (int16_t)k); }
#else
INLINE int within(int v) { return v < INT16_MIN ? INT16_MIN : v > INT16_MAX ? INT16_MAX : v; }
#define EACH(name, args, value)                                  \
    INLINE Shorts name args                                      \
    {                                                            \
        Shorts r;                                                \
        for (int i = 0; i < LANES; ++i) r[i] = (int16_t)(value); \
        return r;                                                \
    }
EACH(plus, (Shorts a, Shorts b), within(a[i] + b[i]))
EACH(minus, (Shorts a, Shorts b), within(a[i] - b[i]))
EACH(lower, (Shorts a, Shorts b), a[i] < b[i] ? a[i] : b[i])
EACH(higher, (Shorts a, Shorts b), a[i] > b[i] ? a[i] : b[i])
EACH(scaled, (Shorts a, int k), (a[i] * k + 0x4000) >> 15)
#endif
INLINE void weave_shorts(int16_t *q, Shorts a, Shorts b)
{
    *(LooseShorts *)q = __builtin_shufflevector(a, b, 0, 8, 1, 9, 2, 10, 3, 11);
    *(LooseShorts *)(q + 8) = __builtin_shufflevector(a, b, 4, 12, 5, 13, 6, 14, 7, 15);
}
#endif
#define SHORTS(p) (*(LooseShorts *)(p))
#define ALL(k) ((Shorts){0} + (int16_t)(k))
INLINE Shorts doubled(Shorts a, int n) { return (Shorts)((Marks)a << n); }

typedef float Reals __attribute__((vector_size(32)));
typedef float LooseReals __attribute__((vector_size(32), aligned(4), may_alias));
typedef uint32_t Wholes __attribute__((vector_size(32)));
typedef uint32_t LooseWholes __attribute__((vector_size(32), aligned(4), may_alias));
typedef int32_t Signed __attribute__((vector_size(32)));
#define REALS(p) (*(LooseReals *)(p))
#define WHOLES(p) (*(LooseWholes *)(p))

// The part of a filter that goes along a row makes one row out of its low and its high half,
// the part that goes down makes two rows out of the next two and what is left of those before.
//
// The factors K and 1/K of F.3.8.2 for both directions come to K*K for LL, 1 for HL and LH and
// 1/(K*K) for HH. The first is applied to the low half if it is said to be of LL, the last is in
// the scale of the subband.
enum { PAD = 64 };  // bytes in front of a row and behind it that may be written
// The first sample is a high one; low is of LL; high is zero and not set. In multiples of LESS:
// how often the samples of low have been doubled more than the others.
enum { ODD = 1, LL = 2, FLAT = 4, LESS = 8 };
typedef struct {
    int size, lag;  // bytes of a sample; rows that are needed before and behind
    void (*load)(void *out, const Block *b, size_t at, int n);
    // low may be NULL for zeros. high is spoilt.
    void (*across)(void *out, const void *low, void *high, void *spare, int w, int how);
    // before and high are the high rows above and below the low one, both NULL for zeros.
    void (*down)(void *const hold[3], void *out, const void *low, const void *before, const void *high, int w);
    // Applied to the only row of a resolution
    void (*single)(void *row, int w, int odd);
} Filter;

// F.3.7: the extension by reflection comes down to one sample more at both ends of a half.
#define MIRROR(x, n) ((x)[-1] = (x)[0], (x)[n] = (x)[(n) - 1])

#define A97 1.586134342059924
#define B97 .052980118572961
#define G97 .882911075530934
#define D97 .443506852043971
#define K97 1.230174104914001
// F.3.6: a single high sample is halved, a low one stays. What takes back the factors above.
#define ALONE(how) ((how) & ODD ? K97 / 2 : (how) & LL ? K97 : 1 / K97)

static void load97(void *out, const Block *b, size_t at, int n)
{
    const int16_t *in = (const int16_t *)b->samples + at;
    float *q = out;
    for (int i = 0; i < n; ++i) q[i] = (float)in[i] * b->scale;
}

INLINE void lift97(float *to, const float *from, const float *by, int n, float k)
{
    for (int i = 0; i < n; i += 8) REALS(to + i) = REALS(from + i) + k * (REALS(by + i) + REALS(by + i + 1));
}

static void weave(void *out, const void *low, const void *high, int w, int odd)
{
    const uint32_t *a = odd ? high : low, *b = odd ? low : high;
    uint32_t *q = out;
    for (int i = 0; i < w; i += 16, a += 8, b += 8, q += 16) {
        Wholes u = WHOLES(a), v = WHOLES(b);
        WHOLES(q) = __builtin_shufflevector(u, v, 0, 8, 1, 9, 2, 10, 3, 11);
        WHOLES(q + 8) = __builtin_shufflevector(u, v, 4, 12, 5, 13, 6, 14, 7, 15);
    }
}

// F.3.8.2
static void across97(void *out, const void *low, void *high, void *spare, int w, int how)
{
    float *l = spare, *h = high;
    int odd = how & ODD, lows = (w + 1 - odd) >> 1, highs = w - lows;
    if (how & FLAT) memset(h, 0, (size_t)highs * sizeof *h);
    if (low) memcpy(l, low, (size_t)lows * sizeof *l);
    else memset(l, 0, (size_t)lows * sizeof *l);
    if (w == 1) {
        *(float *)out = (odd ? *h : *l) * (float)ALONE(how);
        return;
    }
    if (how & LL)
        for (int i = 0; i < lows; i += 8) REALS(l + i) *= (float)(K97 * K97);
    MIRROR(h, highs);
    lift97(l, l, h + odd - 1, lows, -(float)D97);
    MIRROR(l, lows);
    lift97(h, h, l - odd, highs, -(float)G97);
    MIRROR(h, highs);
    lift97(l, l, h + odd - 1, lows, (float)B97);
    MIRROR(l, lows);
    lift97(h, h, l - odd, highs, (float)A97);
    weave(out, l, h, w, odd);
}

static void down97(void *const hold[3], void *out_, const void *low, const void *before, const void *high, int w)
{
    float *l3 = hold[0], *h4 = hold[1], *l5 = hold[2], *out = out_;
    const float *l = low, *h0 = before, *h1 = high;
    for (int x = 0; x < w; x += 8) {
        Reals a = REALS(l + x), b = {0};
        if (h1) {
            a -= (float)D97 * (REALS(h0 + x) + REALS(h1 + x));
            b = REALS(h0 + x);
        }
        b -= (float)G97 * (REALS(l3 + x) + a);
        Reals c = REALS(l3 + x) + (float)B97 * (REALS(h4 + x) + b);
        REALS(out + x) = REALS(h4 + x) + (float)A97 * (REALS(l5 + x) + c);
        REALS(l3 + x) = a;
        REALS(h4 + x) = b;
        REALS(l5 + x) = c;
    }
}

static void single97(void *row, int w, int odd)
{
    float *p = row;
    for (int x = 0; x < w; ++x) p[x] *= (float)ALONE(odd);
}

// The same with 16 bits, factors in 1/32768. What is more than one of a factor is a sum. B is
// twice as large, for halves whose sum has room. K is squared, and halved once or twice.
enum { A16 = 19206, B16 = 3472, G16 = 28931, D16 = 14533, K16 = 16821, K16_1 = 24794, K16_2 = 12397 };

static void short_load97(void *out, const Block *b, size_t at, int n)
{
    const int16_t *in = (const int16_t *)b->samples + at;
    int16_t *q = out;
    for (int i = 0; i < n; i += LANES) SHORTS(q + i) = scaled(doubled(SHORTS(in + i), b->up), b->by);
}

static void short_single97(void *row, int w, int how)
{
    int16_t *p = row;
    double by = ldexp(ALONE(how), -(how / LESS));
    for (int x = 0; x < w; ++x) p[x] = (int16_t)lrint(fmax(INT16_MIN, fmin(p[x] * by, INT16_MAX)));
}

// Half of a sum. One half is rounded up, the other one down, as errors to one side add up.
INLINE Shorts mean(Shorts a, Shorts b) { return (a >> 1) + (b - (b >> 1)); }

static void short_across97(void *out_, const void *low, void *high, void *spare, int w, int how)
{
    int16_t *out = out_, *l = spare, *h = high;
    const int16_t *from = low ? low : l;
    int odd = how & ODD, lows = (w + 1 - odd) >> 1, highs = w - lows;
    if (!low) memset(l, 0, (size_t)lows * sizeof *l);
    if (w == 1) {
        *out = !odd ? *from : how & FLAT ? 0 : *h;
        short_single97(out, 1, odd ? ODD : how);
        return;
    }
    if (!(how & FLAT)) MIRROR(h, highs);
    const int16_t *by = h + odd - 1;
    for (int i = 0; i < lows; i += LANES) {
        Shorts x = SHORTS(from + i);
        if (how >= LESS) x = scaled(x, how >= 2 * LESS ? K16_2 : K16_1);
        else if (how & LL) x = plus(x, scaled(x, K16));
        if (!(how & FLAT)) x = minus(x, scaled(plus(SHORTS(by + i), SHORTS(by + i + 1)), D16));
        SHORTS(l + i) = x;
    }
    MIRROR(l, lows);
    const int16_t *a = l - odd;
    for (int i = 0; i < highs; i += LANES) {
        Shorts x = {0};
        if (!(how & FLAT)) x = SHORTS(h + i);
        SHORTS(h + i) = minus(x, scaled(plus(SHORTS(a + i), SHORTS(a + i + 1)), G16));
    }
    MIRROR(h, highs);
    for (int i = 0; i < lows; i += LANES)
        SHORTS(l + i) = plus(SHORTS(l + i), scaled(mean(SHORTS(by + i), SHORTS(by + i + 1)), B16));
    MIRROR(l, lows);
    for (int i = 0; i < w; i += 2 * LANES, a += LANES, l += LANES, h += LANES, out += 2 * LANES) {
        Shorts s = plus(SHORTS(a), SHORTS(a + 1)), x = plus(plus(SHORTS(h), s), scaled(s, A16));
        if (odd) weave_shorts(out, x, SHORTS(l));
        else weave_shorts(out, SHORTS(l), x);
    }
}

static void short_down97(void *const hold[3], void *out_, const void *low, const void *before, const void *high, int w)
{
    int16_t *l3 = hold[0], *h4 = hold[1], *l5 = hold[2], *out = out_;
    const int16_t *l = low, *h0 = before, *h1 = high;
    for (int x = 0; x < w; x += LANES) {
        Shorts a = SHORTS(l + x), b = {0};
        if (h1) {
            a = minus(a, scaled(plus(SHORTS(h0 + x), SHORTS(h1 + x)), D16));
            b = SHORTS(h0 + x);
        }
        b = minus(b, scaled(plus(SHORTS(l3 + x), a), G16));
        Shorts c = plus(SHORTS(l3 + x), scaled(mean(SHORTS(h4 + x), b), B16));
        Shorts s = plus(SHORTS(l5 + x), c);
        SHORTS(out + x) = plus(plus(SHORTS(h4 + x), s), scaled(s, A16));
        SHORTS(l3 + x) = a;
        SHORTS(h4 + x) = b;
        SHORTS(l5 + x) = c;
    }
}

// F.3.8.1. The sums cannot be trusted to stay within an int if the file is damaged.
static void load53(void *out, const Block *b, size_t at, int n)
{
    int32_t *q = out;
    if (b->wide) memcpy(q, (const int32_t *)b->samples + at, (size_t)n * sizeof *q);
    else
        for (int i = 0; i < n; ++i) q[i] = ((const int16_t *)b->samples)[at + (size_t)i];
}

static void across53(void *out, const void *low_, void *high_, void *spare, int w, int how)
{
    const uint32_t *low = low_;
    uint32_t *l = spare, *h = high_;
    int odd = how & ODD, lows = (w + 1 - odd) >> 1, highs = w - lows;
    if (how & FLAT) memset(h, 0, (size_t)highs * sizeof *h);
    if (!low) low = memset(l, 0, (size_t)lows * sizeof *l);
    if (w == 1) {
        *(int32_t *)out = odd ? (int32_t)*h / 2 : (int32_t)*low;
        return;
    }
    MIRROR(h, highs);
    const uint32_t *by = h + odd - 1;
    for (int i = 0; i < lows; i += 8)
        WHOLES(l + i) = WHOLES(low + i) - (Wholes)((Signed)(WHOLES(by + i) + WHOLES(by + i + 1) + 2) >> 2);
    MIRROR(l, lows);
    by = l - odd;
    for (int i = 0; i < highs; i += 8) WHOLES(h + i) += (Wholes)((Signed)(WHOLES(by + i) + WHOLES(by + i + 1)) >> 1);
    weave(out, l, h, w, odd);
}

static void down53(void *const hold[3], void *out_, const void *low, const void *before, const void *high, int w)
{
    uint32_t *last = hold[2], *out = out_;
    const uint32_t *l = low, *h0 = before, *h1 = high;
    for (int x = 0; x < w; x += 8) {
        Wholes a = WHOLES(l + x), b = {0};
        if (h1) {
            b = WHOLES(h0 + x);
            a -= (Wholes)((Signed)(b + WHOLES(h1 + x) + 2) >> 2);
        }
        WHOLES(out + x) = b + (Wholes)((Signed)(WHOLES(last + x) + a) >> 1);
        WHOLES(last + x) = a;
    }
}

static void single53(void *row, int w, int odd)
{
    int32_t *p = row;
    if (odd)
        for (int x = 0; x < w; ++x) p[x] /= 2;
}

// The same with 16 bits
static void short_load53(void *out, const Block *b, size_t at, int n)
{
    const int16_t *in = (const int16_t *)b->samples + at;
    int16_t *q = out;
    for (int i = 0; i < n; i += LANES) SHORTS(q + i) = SHORTS(in + i);
}

static void short_across53(void *out_, const void *low, void *high, void *spare, int w, int how)
{
    int16_t *out = out_, *l = spare, *h = high;
    const int16_t *from = low ? low : l;
    int odd = how & ODD, lows = (w + 1 - odd) >> 1, highs = w - lows;
    if (!low) memset(l, 0, (size_t)lows * sizeof *l);
    if (w == 1) {
        *out = !odd ? *from : how & FLAT ? 0 : *h / 2;
        return;
    }
    if (!(how & FLAT)) MIRROR(h, highs);
    const int16_t *by = h + odd - 1;
    for (int i = 0; i < lows; i += LANES) {
        Shorts x = SHORTS(from + i);
        if (!(how & FLAT)) x = minus(x, plus(plus(SHORTS(by + i), SHORTS(by + i + 1)), ALL(2)) >> 2);
        SHORTS(l + i) = x;
    }
    MIRROR(l, lows);
    const int16_t *a = l - odd;
    for (int i = 0; i < w; i += 2 * LANES, a += LANES, l += LANES, h += LANES, out += 2 * LANES) {
        Shorts x = plus(SHORTS(a), SHORTS(a + 1)) >> 1;
        if (!(how & FLAT)) x = plus(x, SHORTS(h));
        if (odd) weave_shorts(out, x, SHORTS(l));
        else weave_shorts(out, SHORTS(l), x);
    }
}

static void short_down53(void *const hold[3], void *out_, const void *low, const void *before, const void *high, int w)
{
    int16_t *last = hold[2], *out = out_;
    const int16_t *l = low, *h0 = before, *h1 = high;
    for (int x = 0; x < w; x += LANES) {
        Shorts a = SHORTS(l + x), b = {0};
        if (h1) {
            b = SHORTS(h0 + x);
            a = minus(a, plus(plus(b, SHORTS(h1 + x)), ALL(2)) >> 2);
        }
        SHORTS(out + x) = plus(b, plus(SHORTS(last + x), a) >> 1);
        SHORTS(last + x) = a;
    }
}

static void short_single53(void *row, int w, int odd)
{
    int16_t *p = row;
    if (odd)
        for (int x = 0; x < w; ++x) p[x] /= 2;
}

static const Filter filters[2][2] = {
    // [narrow][exact]
    {{4, 1, load97, across97, down97, single97}, {4, 0, load53, across53, down53, single53}},
    {{2, 1, short_load97, short_across97, short_down97, short_single97},
     {2, 0, short_load53, short_across53, short_down53, short_single53}}};

// Whether 16 bits are enough for the wavelets of a component, and how much finer the steps of
// each resolution can be. The factors are what the filters make at most of a coefficient of each
// subband.
static void set_width(Plane *p)
{
    const double largest = 2250;  // sample of a resolution of a picture, see range_of()
    double most = 0, sum = 0;
    int finer = 2;
    for (int r = 0; r <= p->top; ++r) {
        const Band *b = p->level[r].band;
        double here = b[0].most, along = 0, all = 0;
        if (!r) sum = here;
        else {
            here = fmax(here, fmax(b[1].most, b[2].most));
            // 5/3: a resolution grows by so much over the one below.
            sum += 1.5 * (b[0].most + b[1].most) + 2.25 * b[2].most + 3;
            along = fmax(2.67 * largest + 2.57 * b[0].most, 1.77 * b[1].most + 2.57 * b[2].most);
            all = 3.36 * largest + 2.57 * (b[0].most + b[2].most) + 2.85 * b[1].most;
        }
        // 9/7: one more bit if there is room along the rows, where the numbers are largest, two if
        // there is room for the worst. A sum with all signs at their worst could have no room at
        // all, but does not come from a picture; in a damaged file it stops at the end of the range.
        int room = 4 * fmax(all, 2 * here) < INT16_MAX ? 2 : 2 * fmax(along, 2 * here) < INT16_MAX ? 1 : 0;
        if (room < finer) finer = room;
        p->level[r].finer = finer;
        most = fmax(most, here);
    }
    p->narrow = p->c->exact ? sum < INT16_MAX / 2 && p->depth <= 12 : most < INT16_MAX / 3.36;
#ifdef EMIPDF_NO_SHORT_WAVELETS
    p->narrow = false;
#endif
}

// The components that Annex G mixes have to be alike.
static void set_alike(Plane *p)
{
    bool all = p[0].narrow && p[1].narrow && p[2].narrow;
    int finer = 2;
    for (int c = 0; c < 3; ++c)
        if (p[c].level[p[c].top].finer < finer) finer = p[c].level[p[c].top].finer;
    for (int c = 0; c < 3; ++c) {
        p[c].narrow = all;
        p[c].level[p[c].top].finer = finer;
    }
}

// One resolution of a component. It hands out its rows from top to bottom and takes those of
// the resolution below as it needs them. Rows with even numbers are made of LL and HL, those
// with odd ones of LH and HH; after the filter across they wait in low and high.
typedef struct Stage {
    struct Stage *below;  // NULL for LL alone
    const Level *l;
    const Filter *f;
    int w, y, fed, next;  // y: the row to hand out; next: of the resolution below
    bool begun;
    Byte *low[4], *high[4], *hold[3], *out, *half[2];
    int high_is[4];
    const Byte *low_row[4], *high_row[4], *before, *zero;  // rows are NULL if they are zero
} Stage;

// Rows below the last one and above the first one are reflected.
static int reflect(int y, int y0, int y1)
{
    while (y < y0 || y >= y1) y = y < y0 ? 2 * y0 - y : 2 * (y1 - 1) - y;
    return y;
}

// A row of a subband. False, and nothing set, if all of it is zero.
static bool band_row(const Filter *f, const Band *b, int y, Byte *out)
{
    if (!b->cols) return false;
    int row = (y >> b->high) - b->top;
    if (!b->used[row]) return false;
    const Block *k = b->block + (size_t)row * b->cols;
    int top = (b->top + row) << b->high;
    if (top < b->y0) top = b->y0;
    for (int i = 0, x = b->x0; i < b->cols; ++i, ++k) {
        int64_t edge = (int64_t)(b->left + i + 1) << b->wide;
        int end = edge < b->x1 ? (int)edge : b->x1, n = end - x;
        if (k->samples) f->load(out, k, (size_t)(y - top) * n, n);
        else memset(out, 0, (size_t)n * f->size);
        out += (size_t)n * f->size;
        x = end;
    }
    return true;
}

static const Byte *next_row(Stage *s);

static const Byte *join_halves(Stage *s, const Byte *low, const Band *high, int y, Byte *out, int how)
{
    bool any = band_row(s->f, high, y, s->half[0]);
    if (!low && !any) return NULL;
    s->f->across(out, low, s->half[0], s->half[1], s->w, how | (s->l->x0 & ODD) | (any ? 0 : FLAT));
    return out;
}

static const Byte *low_row(Stage *s, int n)
{
    for (; s->next <= n; ++s->next) {
        int k = s->next & 3;
        s->low_row[k] = join_halves(s, next_row(s->below), s->l->band, s->next, s->low[k],
                                    LL + LESS * (s->below->l->finer - s->l->finer));
    }
    return s->low_row[n & 3];
}

static const Byte *high_row(Stage *s, int n)
{
    int k = n & 3;
    if (s->high_is[k] != n) {
        s->high_is[k] = n;
        const Byte *low = band_row(s->f, s->l->band + 1, n, s->out) ? s->out : NULL;
        s->high_row[k] = join_halves(s, low, s->l->band + 2, n, s->high[k], 0);
    }
    return s->high_row[k];
}

static const Byte *next_row(Stage *s)
{
    const Level *l = s->l;
    int y = s->y++;
    if (!s->below) return band_row(s->f, l->band, y, s->out) ? s->out : NULL;
    if (l->y1 - l->y0 == 1) {
        const Byte *row = y & 1 ? high_row(s, y >> 1) : low_row(s, y >> 1);
        if (row) s->f->single(memcpy(s->out, row, (size_t)s->w * s->f->size), s->w, y & 1);
        return row ? s->out : NULL;
    }
    while (s->fed < ((y + 1) >> 1) + s->f->lag) {
        int n = ++s->fed;
        // out may hold a half of the high row, but it is written only afterwards.
        const Byte *high = high_row(s, reflect(2 * n + 1, l->y0, l->y1) >> 1),
                   *low = low_row(s, reflect(2 * n, l->y0, l->y1) >> 1);
        const Byte *before = s->begun ? s->before : high;
        s->begun = true;
        s->before = high;
        if (before && !high) high = s->zero;
        if (high && !before) before = s->zero;
        s->f->down((void *const *)s->hold, s->out, low ? low : s->zero, before, high, s->w);
    }
    return y & 1 ? s->out : s->hold[2];
}

// A place for a row of w samples.
static size_t row_size(int w, int size) { return ((size_t)w * size + 3 * PAD - 1) & ~(size_t)(PAD - 1); }

static Byte *cut_row(Byte **memory, int w, int size)
{
    Byte *p = *memory + PAD;
    *memory += row_size(w, size);
    return p;
}

static Byte *cut(Byte **memory, size_t size)
{
    Byte *p = *memory;
    *memory += (size + PAD - 1) & ~(size_t)(PAD - 1);
    return p;
}

// What set_stages() takes at most.
static size_t stage_size(const Plane *p)
{
    int size = p->narrow ? 2 : 4;
    size_t n = ((size_t)(p->top + 1) * sizeof(Stage) + PAD - 1) & ~(size_t)(PAD - 1);
    for (int r = 0; r <= p->top; ++r) n += (r ? 14 : 1) * row_size(p->level[r].x1 - p->level[r].x0, size);
    return n + row_size(p->level[p->top].x1 - p->level[p->top].x0, size);
}

// Gets the resolutions of a component ready to hand out the rows from y on.
static Stage *set_stages(const Plane *p, int y, Byte **memory)
{
    const Filter *f = filters[p->narrow] + p->c->exact;
    Stage *all = (Stage *)cut(memory, (size_t)(p->top + 1) * sizeof *all);
    int w = p->level[p->top].x1 - p->level[p->top].x0;
    const Byte *zero = memset(cut_row(memory, w, f->size), 0, (size_t)w * f->size);
    for (int r = p->top; r >= 0; --r) {
        Stage *s = all + r;
        const Level *l = p->level + r;
        *s = (Stage){.below = r ? s - 1 : NULL, .l = l, .f = f, .w = l->x1 - l->x0, .y = y, .zero = zero};
        s->out = cut_row(memory, s->w, f->size);
        if (!r) break;
        for (int i = 0; i < 4; ++i) {
            s->low[i] = cut_row(memory, s->w, f->size);
            s->high[i] = cut_row(memory, s->w, f->size);
            s->high_is[i] = -1;
        }
        for (int i = 0; i < 3; ++i) memset(s->hold[i] = cut_row(memory, s->w, f->size), 0, (size_t)s->w * f->size);
        s->half[0] = cut_row(memory, s->w, f->size);
        s->half[1] = cut_row(memory, s->w, f->size);
        // So many rows before y have a part in it.
        int first = (y >> 1) - f->lag - 1, begin = (l->y0 + 1) >> 1;
        s->fed = first - 1;
        s->next = first > begin && l->y1 - l->y0 > 8 ? first : begin;
        y = s->next;
    }
    return all + p->top;
}

// ---- Annex G: colours, and the rows of the picture ------------------------------

// From the numbers around zero to the steps of a row. With more than 8 bits half a step of 8
// bits is taken off, so that those who round to the nearest get the leading bits.
typedef struct {
    int half, finer, low, top, up, less;
} Range;

static Range range_of(const Plane *p)
{
    int depth = p->depth, up = doublings(depth), less = depth > 8 ? 8 : 0, top = (1 << depth) - 1;
    if (p->c->exact) return (Range){1 << (depth - 1), 0, up < 0 ? less << -up : less >> up, top, up, less};
    int half = depth < 8 ? 8 << depth : 2048;
    int finer = p->level[p->top].finer;
    return (Range){(half << finer) + (1 << finer >> 1), finer, less, up < 0 ? top >> -up : top << up, 0, less};
}

INLINE Shorts shown(Shorts v, const Range *r)
{
    v = higher(lower(plus(v, ALL(r->half)) >> r->finer, ALL(r->top)), ALL(r->low));
    return doubled(v, r->up) - ALL(r->less);
}

// G.2 and G.3 with 16 bits
INLINE void short_mix(const int16_t *const in[3], int16_t *const out[3], bool exact, const Range *r, int w)
{
    for (int x = 0; x < w; x += LANES) {
        Shorts y = SHORTS(in[0] + x), u = SHORTS(in[1] + x), v = SHORTS(in[2] + x), a, b, c;
        if (exact) {
            b = minus(y, plus(u, v) >> 2);
            a = plus(v, b);
            c = plus(u, b);
        } else {
            a = plus(y, plus(v, scaled(v, 13173)));                  // 1.402
            b = minus(y, plus(scaled(u, 11277), scaled(v, 23401)));  // .344136 and .714136
            c = plus(y, plus(u, scaled(u, 25297)));                  // 1.772
        }
        SHORTS(out[0] + x) = shown(a, r);
        SHORTS(out[1] + x) = shown(b, r);
        SHORTS(out[2] + x) = shown(c, r);
    }
}

// The same with 32 bits, still around zero
static void mix(const Byte *const in[3], Byte *const out[3], bool exact, int w)
{
    if (exact) {
        const uint32_t *y = (const uint32_t *)in[0], *u = (const uint32_t *)in[1], *v = (const uint32_t *)in[2];
        uint32_t *r = (uint32_t *)out[0], *g = (uint32_t *)out[1], *b = (uint32_t *)out[2];
        for (int x = 0; x < w; ++x) {
            uint32_t k = y[x] - (uint32_t)((int32_t)(u[x] + v[x]) >> 2);
            r[x] = v[x] + k;
            g[x] = k;
            b[x] = u[x] + k;
        }
    } else {
        const float *y = (const float *)in[0], *u = (const float *)in[1], *v = (const float *)in[2];
        float *r = (float *)out[0], *g = (float *)out[1], *b = (float *)out[2];
        for (int x = 0; x < w; ++x) {
            r[x] = y[x] + 1.402f * v[x];
            g[x] = y[x] - .344136f * u[x] - .714136f * v[x];
            b[x] = y[x] + 1.772f * u[x];
        }
    }
}

static void show(const Plane *p, const Byte *in, int16_t *out, int w)
{
    const Range r = range_of(p);
    if (!in)
        for (int x = 0; x < w; x += LANES) SHORTS(out + x) = shown((Shorts){0}, &r);
    else if (p->narrow)
        for (int x = 0; x < w; x += LANES) SHORTS(out + x) = shown(SHORTS((const int16_t *)in + x), &r);
    else if (p->c->exact) {
        const int32_t *v = (const int32_t *)in;
        int low = r.low - r.half, top = r.top - r.half, up = r.up > 0 ? r.up : 0, down = r.up < 0 ? -r.up : 0;
        for (int x = 0; x < w; ++x) {
            int k = v[x] < low ? low : v[x] > top ? top : v[x];
            out[x] = (int16_t)(((k + r.half) << up >> down) - r.less);
        }
    } else {
        const float *v = (const float *)in;
        float low = (float)(r.low - r.half), top = (float)(r.top - r.half), half = (float)r.half + .5f;
        for (int x = 0; x < w; ++x) {
            float k = v[x] > low ? v[x] : low;
            k = k < top ? k : top;
            out[x] = (int16_t)((int)(k + half) - r.less);
        }
    }
}

// Where a column or a row of tiles begins, in the samples of a component.
static int edge(const Decoder *d, int part, int tile, bool down)
{
    int64_t a = down ? d->y0 : d->x0, b = down ? d->y1 : d->x1, step = down ? d->part[part].dy : d->part[part].dx;
    int64_t at = (down ? d->ty : d->tx) + tile * (down ? d->th : d->tw);
    at = at < a ? a : at > b ? b : at;
    return (int)(halved((at + step - 1) / step, d->level) - halved((a + step - 1) / step, d->level));
}

// The rows of a group of components over all tiles beside each other.
typedef struct {
    const Group *g;
    int y, end, tiles;  // the next row, the first one of the next tiles, and which tiles are at work
    bool gray;          // the differences of the colours are zero
    int *at;            // where the columns of tiles begin
    Stage **stage;      // the finest resolution of each component of each tile, NULL if it is zero
    Byte *memory, *zero, *mixed[3];
    int16_t *row[3];
} Lane;

struct JpxRows {
    Decoder *d;
    int y;
    Lane lane[MAX_PARTS];
    int16_t *own[MAX_PARTS];  // a row for each channel
};

static Tile *tile_at(const Decoder *d, int down, int across) { return d->tile + (size_t)down * d->across + across; }

static void next_tiles(const Decoder *d, Lane *k)
{
    int begin;
    do {
        begin = edge(d, k->g->part, ++k->tiles, true);
        k->end = edge(d, k->g->part, k->tiles + 1, true);
    } while (k->end <= k->y);
    Byte *memory = k->memory;
    k->gray = k->g->parts == 3;
    for (int i = 0; i < d->across; ++i) {
        const Tile *t = tile_at(d, k->tiles, i);
        for (int c = 0; c < k->g->parts; ++c) {
            const Plane *p = t->plane ? t->plane + k->g->part + c : NULL;
            Stage **s = k->stage + i * k->g->parts + c;
            *s = NULL;
            if (!p || !p->any || k->at[i] == k->at[i + 1]) continue;
            if (c) k->gray = false;
            *s = set_stages(p, p->level[p->top].y0 + k->y - begin, &memory);
        }
        k->gray = k->gray && t->plane && t->sequence.mixed;
    }
}

static void next_rows(const Decoder *d, Lane *k)
{
    if (k->y == k->end) next_tiles(d, k);
    for (int i = 0; i < d->across; ++i) {
        const Tile *t = tile_at(d, k->tiles, i);
        int x = k->at[i], w = k->at[i + 1] - x;
        const Byte *in[3] = {0};
        for (int c = 0; w && c < k->g->parts; ++c) {
            Stage *s = k->stage[i * k->g->parts + c];
            if (s) in[c] = next_row(s);
        }
        const Plane *p = t->plane ? t->plane + k->g->part : NULL;
        bool mixed = k->g->parts == 3 && t->plane && t->sequence.mixed && !k->gray;
        if (mixed)
            for (int c = 0; c < 3; ++c)
                if (!in[c]) in[c] = k->zero;
        if (mixed && p->narrow) {
            const Range r = range_of(p);
            const int16_t *const from[3] = {(const int16_t *)in[0], (const int16_t *)in[1], (const int16_t *)in[2]};
            int16_t *const to[3] = {k->row[0] + x, k->row[1] + x, k->row[2] + x};
            if (p->c->exact) short_mix(from, to, true, &r, w);
            else short_mix(from, to, false, &r, w);
            continue;
        }
        if (mixed) {
            mix(in, k->mixed, p->c->exact, w);
            for (int c = 0; c < 3; ++c) in[c] = k->mixed[c];
        }
        for (int c = 0; c < (k->gray ? 1 : k->g->parts); ++c) {
            if (p) show(p + c, in[c], k->row[c] + x, w);
            else memset(k->row[c] + x, 0, (size_t)w * sizeof(int16_t));
        }
    }
    ++k->y;
}

// ---- The whole ----------------------------------------------------------------

// The code blocks of a subband that hold anything. At first they are only counted.
static bool add_tasks(Decoder *d, Plane *p, const Level *l, Band *b, bool count, size_t *n, size_t *size)
{
    const Coding *c = p->c;
    for (int i = 0; b->block && i < b->cols * b->rows; ++i) {
        Block *k = b->block + i;
        int planes = b->planes + c->shift - k->zeros;
        if (!k->passes || planes <= 0) continue;
        if (planes > MAX_PLANES) return false;
        int64_t x0 = (int64_t)(b->left + i % b->cols) << b->wide, y0 = (int64_t)(b->top + i / b->cols) << b->high;
        int64_t x1 = x0 + (1 << b->wide), y1 = y0 + (1 << b->high);
        int w = (int)((x1 < b->x1 ? x1 : b->x1) - (x0 > b->x0 ? x0 : b->x0));
        int h = (int)((y1 < b->y1 ? y1 : b->y1) - (y0 > b->y0 ? y0 : b->y0));
        if (count) b->used[i / b->cols] = 1;
        else d->task[*n] = (Task){.block = k, .band = b, .plane = p, .level = l, .w = w, .h = h, .at = *size};
        ++*n;
        *size += ((size_t)w * h * (c->exact && planes > 15 ? 4 : 2) + 63) & ~(size_t)63;
    }
    return true;
}

static bool set_tasks(Decoder *d)
{
    for (int pass = 0; pass < 2; ++pass) {
        size_t n = 0, size = 0;
        for (int i = 0; i < d->across * d->down; ++i)
            for (int c = 0; d->tile[i].plane && c < d->parts; ++c) {
                Plane *p = d->tile[i].plane + c;
                for (int r = 0; r <= p->top; ++r)
                    for (int j = 0; j < p->level[r].bands; ++j)
                        if (p->level[r].wanted &&
                            !add_tasks(d, p, p->level + r, p->level[r].band + j, !pass, &n, &size))
                            return false;
            }
        if (pass || !n) break;
        d->tasks = (int)n;
        d->task = room(d, n, sizeof *d->task);
        d->samples = mem_new(size + PAD, 1);
        if (!d->task || !d->samples) return false;
        if (size > 1 << 22) mem_dense(d->samples);
    }
    // Several small ones at once: a thread takes longer to wake than such a block to decode.
    size_t total = 0, sum = 0;
    for (int pass = 0; pass < 2; ++pass)
        for (int i = 0; i < d->tasks; ++i) {
            size_t size = 64;
            for (uint32_t k = d->task[i].block->first; k; k = d->piece[k].next) size += d->piece[k].size;
            if (!pass) {
                total += size;
                continue;
            }
            if (!i && !(d->batch = room(d, (size_t)d->tasks + 1, sizeof *d->batch))) return false;
            if (!i || sum >= fmax(3000, (double)total / (8 * pool_threads(d->pool)))) {
                d->batch[d->batches++] = i;
                sum = 0;
            }
            sum += size;
        }
    if (d->batches) d->batch[d->batches] = d->tasks;
    return true;
}

// How the coefficients that have been found are to be treated
static void set_planes(Decoder *d)
{
    for (int i = 0; i < d->tasks; ++i) {
        Band *b = d->task[i].band;
        d->task[i].plane->any |= d->task[i].most > 0;
        b->most = fmaxf(b->most, (float)d->task[i].most * (d->task[i].plane->c->exact ? 1 : b->scale));
    }
    for (int i = 0; i < d->across * d->down; ++i) {
        Plane *p = d->tile[i].plane;
        for (int c = 0; p && c < d->parts; ++c) set_width(p + c);
        if (p && d->tile[i].sequence.mixed) set_alike(p);
        for (int c = 0; p && c < d->parts; ++c)
            for (int r = 0; r <= p[c].top && (p[c].c->exact || !p[c].narrow); ++r) p[c].level[r].finer = 0;
    }
    for (int i = 0; i < d->tasks; ++i) {
        const Task *k = d->task + i;
        double scale = ldexp(k->band->scale, k->block->down + k->level->finer);
        k->block->scale = (float)scale;
        for (; scale >= 1 && k->block->up < 15; ++k->block->up) scale *= .5;
        k->block->by = (int16_t)fmin(lrint(scale * 32768), INT16_MAX);
    }
}

// Which components go together, and what memory their rows take.
static bool set_groups(Decoder *d)
{
    bool mixed = false;
    for (int i = 0; i < d->across * d->down; ++i) mixed |= d->tile[i].plane && d->tile[i].sequence.mixed;
    d->rows = sizeof(JpxRows) + PAD;
    for (int i = 0; i < d->parts;) {
        Group *g = d->group + d->groups;
        *g = (Group){.part = i, .parts = mixed && !i ? 3 : 1};
        bool used = false;
        for (int c = 0; c < g->parts; ++c) {
            used |= d->part[i + c].used;
            d->part[i + c].group = d->groups;
        }
        i += g->parts;
        if (!used) continue;
        ++d->groups;
        for (int down = 0; down < d->down; ++down) {
            size_t size = 0;
            for (int across = 0; across < d->across; ++across) {
                const Plane *p = tile_at(d, down, across)->plane;
                for (int c = 0; p && c < g->parts; ++c) size += p[g->part + c].any ? stage_size(p + g->part + c) : 0;
                if (size > MAX_ROWS) return false;
            }
            if (size > g->size) g->size = size;
        }
        for (int k = 0; k < d->across; ++k) {
            int w = edge(d, g->part, k + 1, false) - edge(d, g->part, k, false);
            if (w > g->wide) g->wide = w;
        }
        d->rows += g->size + 4 * row_size(g->wide, 4) + (size_t)g->parts * row_size(d->part[g->part].w, 2) +
                   (size_t)(d->across + 1) * (sizeof(int) + (size_t)g->parts * sizeof(Stage *)) + 2 * PAD;
    }
    d->rows += (size_t)d->channels * row_size(d->picture.w, 2);
    return d->rows <= MAX_ROWS;
}

JpxRows *jpx_rows(Jpx *d, int slot, int y)
{
    JpxRows *r = desk(d, slot, d->rows);
    if (!r) return NULL;
    Byte *memory = (Byte *)r;
    cut(&memory, sizeof *r);
    r->d = d;
    r->y = y;
    for (int i = 0; i < d->groups; ++i) {
        const Group *g = d->group + i;
        Lane *k = r->lane + i;
        *k = (Lane){.g = g, .y = (int)((int64_t)y * d->part[g->part].h / d->picture.h), .tiles = -1};
        k->at = (int *)cut(&memory, (size_t)(d->across + 1) * sizeof *k->at);
        for (int c = 0; c <= d->across; ++c) k->at[c] = edge(d, g->part, c, false);
        k->stage = (Stage **)cut(&memory, (size_t)d->across * g->parts * sizeof *k->stage);
        k->zero = memset(cut_row(&memory, g->wide, 4), 0, (size_t)g->wide * 4);
        for (int c = 0; c < 3; ++c) k->mixed[c] = cut_row(&memory, g->wide, 4);
        for (int c = 0; c < g->parts; ++c) k->row[c] = (int16_t *)cut_row(&memory, d->part[g->part].w, 2);
        k->memory = memory;
        memory += g->size;
        next_tiles(d, k);
    }
    for (int i = 0; i < d->channels; ++i) r->own[i] = (int16_t *)cut_row(&memory, d->picture.w, 2);
    return r;
}

void jpx_next(JpxRows *r, const int16_t *row[])
{
    const Decoder *d = r->d;
    int y = r->y++, w = d->picture.w;
    for (int i = 0; i < d->channels; ++i) {
        const Channel *c = d->channel + i;
        int n = d->part[c->part].w, at = (int)((int64_t)y * d->part[c->part].h / d->picture.h);
        Lane *k = r->lane + d->part[c->part].group;
        while (k->y <= at) next_rows(d, k);
        const int16_t *in = k->row[k->gray ? 0 : c->part - k->g->part];
        int16_t *own = r->own[i];
        // The places of a picture take the samples of a coarser component that are nearest.
        if (n != w) {
            if (n == (w + 1) >> 1)
                for (int x = 0; x < w; ++x) own[x] = in[x >> 1];
            else
                for (int x = 0; x < w; ++x) own[x] = in[(int64_t)x * n / w];
            in = own;
        }
        if (c->values) {
            for (int x = 0; x < w; ++x) own[x] = (int16_t)(c->values[(in[x] + 8) >> 4] << 4);
            in = own;
        }
        row[i] = in;
    }
    if (!d->ycc) return;
    // IEC 61966-2-1, amendment 1: the middle of the second and third channel is 128.
    for (int x = 0; x < w; ++x) {
        const float luma = row[0][x] + .5f, blue = (float)(row[1][x] - 2048), red = (float)(row[2][x] - 2048);
        const float to[3] = {luma + 1.402f * red, luma - .344136f * blue - .714136f * red, luma + 1.772f * blue};
        for (int i = 0; i < 3; ++i) r->own[i][x] = (int16_t)(to[i] < 0 ? 0 : to[i] > 4080 ? 4080 : to[i]);
    }
    for (int i = 0; i < 3; ++i) row[i] = r->own[i];
}

static bool put_strip(void *arg, int index, int slot)
{
    Decoder *d = arg;
    int w = d->picture.w, h = d->picture.h, n = d->taken;
    int a = (int)((int64_t)h * index / d->strips), b = (int)((int64_t)h * (index + 1) / d->strips);
    JpxRows *r = jpx_rows(d, slot, a);
    if (!r) return false;
    for (int y = a; y < b; ++y) {
        const int16_t *row[MAX_PARTS];
        jpx_next(r, row);
        Byte *out = d->out + (size_t)y * w * n;
        if (n == 1)
            for (int x = 0; x < w; ++x) out[x] = (Byte)((row[0][x] + 8) >> 4);
        else if (n == 3)
            for (int x = 0; x < w; ++x)
                for (int i = 0; i < 3; ++i) out[3 * x + i] = (Byte)((row[i][x] + 8) >> 4);
        else
            for (int i = 0; i < n; ++i)
                for (int x = 0; x < w; ++x) out[(size_t)x * n + i] = (Byte)((row[i][x] + 8) >> 4);
    }
    return true;
}

// Each strip begins its wavelets anew, which costs about twenty rows of them.
int jpx_strips(const Jpx *d, int rows, double more)
{
    int threads = pool_threads(d->pool), most = (int)(MAX_READERS / d->rows);
    double row = (double)d->picture.w * d->channels, all = row * rows + more;
    int n = (int)ceil(fmin(all / fmax(all / (2 * threads), 1 << 16), all / (32 * row)));
    return n < 1 ? 1 : most < threads && n > most ? most ? most : 1 : n;
}

static bool set_picture(Decoder *d)
{
    JpxPicture *p = &d->picture;
    double step = 1 << d->level;
    p->level = d->level;
    p->x0 = (double)d->x0 / step;
    p->y0 = (double)d->y0 / step;
    p->x1 = (double)d->x1 / step;
    p->y1 = (double)d->y1 / step;
    p->w = (int)(halved(d->x1, d->level) - halved(d->x0, d->level));
    p->h = (int)(halved(d->y1, d->level) - halved(d->y0, d->level));
    p->n = d->channels;
    if (p->w < 1 || p->h < 1 || p->w > MAX_ROW || p->h > MAX_ROW || (int64_t)p->w * p->h > MAX_SAMPLES / p->n)
        return false;
    for (int i = 0; i < d->parts; ++i) {
        int dx = d->part[i].dx, dy = d->part[i].dy;
        d->part[i].w = (int)(halved((d->x1 + dx - 1) / dx, d->level) - halved((d->x0 + dx - 1) / dx, d->level));
        d->part[i].h = (int)(halved((d->y1 + dy - 1) / dy, d->level) - halved((d->y0 + dy - 1) / dy, d->level));
        if (d->part[i].used && (d->part[i].w < 1 || d->part[i].h < 1)) return false;
    }
    return true;
}

static bool decode(Decoder *d, Bytes file, int level)
{
    Boxes b = {.code = {file.data, file.data + file.len}};
    if (file.len < 4) return false;
    if (file.data[0] != 0xff || file.data[1] != 0x4f) {
        Input all = b.code;
        b.code = (Input){0};
        read_boxes(all, false, &b);
    }
    Input s = b.code;
    if (left(&s) < 6 || get(&s, 2) != SOC || get(&s, 2) != SIZ) return false;
    size_t size = get(&s, 2);
    if (size < 2 || size - 2 > left(&s)) return false;
    Input m = {s.p, s.p + size - 2};
    s.p = m.end;
    if (!read_size(d, &m) || !read_header(d, &s, NULL, d->packed) || !d->sequence.layers) return false;
    for (int i = 0; i < d->parts; ++i)
        if (!d->coding[i].coded || !d->coding[i].measured) return false;
    d->tile = room(d, (size_t)(d->across * d->down), sizeof *d->tile);
    if (!d->tile || !read_tiles(d, s)) return false;
    d->level = level;
    for (int i = 0; i < d->across * d->down; ++i)
        for (int c = 0; d->tile[i].begun && c < d->parts; ++c)
            if (d->tile[i].coding[c].halvings < d->level) d->level = d->tile[i].coding[c].halvings;
    if (!set_channels(d, &b) || !set_picture(d)) return false;
    for (int i = 0; i < d->across * d->down; ++i) {
        if (!d->tile[i].begun) continue;
        if (!set_tile(d, d->tile + i, i)) return false;
        read_packets(d, d->tile + i);
    }
    set_tables(&d->tables);
    int threads = pool_threads(d->pool);
    d->scratch = room(d, (size_t)threads, sizeof *d->scratch);
    d->scratch_size = room(d, (size_t)threads, sizeof *d->scratch_size);
    if (!d->scratch || !d->scratch_size || !set_tasks(d) || !parallel(d->pool, d->batches, decode_batch, d))
        return false;
    set_planes(d);
    return set_groups(d);
}

Jpx *jpx_open(Pool *pool, Bytes file, int level, bool raw, JpxPicture *out)
{
    *out = (JpxPicture){0};
    Decoder *d = mem_zero(1, sizeof *d);
    if (!d) return NULL;
    d->pool = pool;
    d->raw = raw;
    d->space = MAX_SPACE;
    d->work = file.len < MAX_WORK >> 8 ? (1 << 22) + (int64_t)file.len * 256 : MAX_WORK;
    d->pieces = 1;
    bool ok = decode(d, file, level);
    mem_free(d->piece);
    d->piece = NULL;
    if (!ok) {
        jpx_close(d);
        return NULL;
    }
    *out = d->picture;
    return d;
}

void jpx_close(Jpx *d)
{
    if (!d) return;
    for (int i = 0; d->scratch && d->scratch_size && i < pool_threads(d->pool); ++i) mem_free(d->scratch[i]);
    mem_free(d->samples);
    mem_free(d->piece);
    reset(&d->arena);
    mem_free(d);
}

int jpx_inks(const JpxPicture *q, int parts)
{
    const int own = q->own && q->own < q->inks ? q->own : q->inks;
    if (!parts) return q->foreign ? 0 : own;
    // One more than there should be is opacity, even if the file does not say so.
    return parts == q->inks || parts == own || (!q->own && parts == q->inks - 1) ? parts : 0;
}

bool jpx_samples(Jpx *d, int n, Buffer *out)
{
    size_t size = (size_t)d->picture.w * d->picture.h * n;
    if (n < 1 || n > d->channels || !reserve(out, size, MAX_SAMPLES)) return false;
    out->len = size;
    d->out = out->data;
    d->taken = n;
    d->strips = jpx_strips(d, d->picture.h, 0);
    if (parallel(d->pool, d->strips, put_strip, d)) return true;
    discard(out);
    return false;
}
