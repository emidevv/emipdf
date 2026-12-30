// SPDX-License-Identifier: AGPL-3.0-or-later
#include "codes.h"
#include "native_fitz.h"
#include <mupdf/pdf.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t low, high;
    uint8_t n;
    bool rect;  // every byte of low <= the corresponding byte of high
} Space;

enum { NONE_BIT = 1u << 31 };
typedef struct {
    uint32_t low, high, out, order;  // NONE_BIT in order marks an unmapped entry
} Span;

typedef struct {
    Buffer spans[4];  // Span[] grouped by code byte length (1..4)
    bool sorted[4];
    bool overlap[4];
} Ranges;

struct OwnMap {
    pdf_cmap map;
    Buffer spaces;  // Space[]
    Ranges mapped, notdef;
};

typedef struct {
    Lexer s;
    OwnMap *own;
    Buffer text;
    uint32_t seq[4];
} Reader;

static bool is_rect(uint32_t low, uint32_t high, int n)
{
    for (int k = 0; k < n; ++k) {
        unsigned shift = (unsigned)(8 * (n - 1 - k));
        if (((low >> shift) & 255) > ((high >> shift) & 255)) return false;
    }
    return true;
}

// The bytes of a code, at most four, or 0.
static size_t code(Reader *r, Obj v, uint32_t *value)
{
    if (v.kind != STRING || !unquote(v, &r->text, 64) || !r->text.len || r->text.len > 4) return 0;
    *value = 0;
    for (size_t i = 0; i < r->text.len; ++i) *value = *value << 8 | r->text.data[i];
    return r->text.len;
}

// A character in UTF-16. Several of them count as none.
static bool character(Reader *r, Obj v, uint32_t *value)
{
    if (v.kind != STRING || !unquote(v, &r->text, 4096) || r->text.len < 2 || r->text.len & 1) return false;
    const Byte *b = r->text.data;
    unsigned one = b[0] << 8 | b[1], two = r->text.len == 4 ? b[2] << 8 | b[3] : 0;
    bool pair = one >> 10 == 0xd800 >> 10 && two >> 10 == 0xdc00 >> 10;
    *value = pair ? 0x10000 + ((one & 1023) << 10 | (two & 1023)) : r->text.len == 2 ? one : UINT32_MAX;
    return true;
}

static bool lengths(Reader *r)
{
    enum { MOST_SPACES = 4096 };
    for (;;) {
        Obj v = token(&r->s);
        uint32_t low, high;
        if (word(v, "endcodespacerange")) return true;
        size_t n = code(r, v, &low);
        if (!n || code(r, token(&r->s), &high) != n || low > high) return false;
        Space sp = {low, high, (uint8_t)n, is_rect(low, high, (int)n)};
        if (!append(&r->own->spaces, &sp, sizeof sp, MOST_SPACES * sizeof sp)) return false;
    }
}

static bool add_span(Reader *r, Ranges *set, size_t len, uint32_t low, uint32_t high, uint32_t out, bool none)
{
    enum { MOST_SPANS = 1u << 18 };
    size_t k = len - 1;
    uint32_t seq = r->seq[k]++;
    if (seq >= MOST_SPANS) return false;
    size_t count = set->spans[k].len / sizeof(Span);
    if (count) {
        const Span *prev = (const Span *)(const void *)set->spans[k].data + count - 1;
        if (low <= prev->high) set->sorted[k] = false;
    }
    Span sp = {low, high, out, seq | (none ? NONE_BIT : 0u)};
    return append(&set->spans[k], &sp, sizeof sp, MOST_SPANS * sizeof sp);
}

enum Mapping { CID, BF, NOTDEF };

// Lines with a code, or the first and the last one of a range, and with what
// they stand for. A code that comes twice stands for the last. Ranges that
// cover each other over and over are quicker in the library, which splits them.
static bool lines(Reader *r, const char *end, bool range, enum Mapping kind)
{
    enum { MOST_ARRAY = 65536 };
    const bool unicode = kind == BF;
    Ranges *set = kind == NOTDEF ? &r->own->notdef : &r->own->mapped;
    for (;;) {
        Obj v = token(&r->s);
        uint32_t low, high, out;
        size_t n;
        if (word(v, end)) return true;
        size_t len = code(r, v, &low);
        if (!len) return false;
        high = low;
        if (range && code(r, token(&r->s), &high) != len) return false;
        if (low > high) return false;
        v = token(&r->s);
        if (v.kind == ARRAY && unicode && range) {
            if ((uint64_t)high - low + 1 > MOST_ARRAY) return false;
            uint64_t cur = low;
            for (; (v = token(&r->s)).kind != RBRACKET; ++cur) {
                if (cur > high || !character(r, v, &out)) return false;
                if (!add_span(r, set, len, (uint32_t)cur, (uint32_t)cur, out, out == UINT32_MAX)) return false;
            }
            if (cur <= high) return false;
            continue;
        }
        if (unicode ? !character(r, v, &out) : !natural(v, 0xffffff, &n)) return false;
        if (!unicode) out = (uint32_t)n;
        if (!add_span(r, set, len, low, high, out, unicode && out == UINT32_MAX)) return false;
    }
}

static int by_low(const void *one, const void *other)
{
    const Span *a = one, *b = other;
    if (a->low != b->low) return a->low < b->low ? -1 : 1;
    uint32_t oa = a->order & ~NONE_BIT, ob = b->order & ~NONE_BIT;
    return oa < ob ? -1 : oa > ob;
}

static int by_order(const void *one, const void *other)
{
    const Span *a = one, *b = other;
    uint32_t oa = a->order & ~NONE_BIT, ob = b->order & ~NONE_BIT;
    return oa < ob ? -1 : oa > ob;
}

static bool finalize_spans(Ranges *own)
{
    enum { MOST_OVERLAP = 1024 };
    for (int k = 0; k < 4; ++k) {
        size_t n = own->spans[k].len / sizeof(Span);
        if (n <= 1 || own->sorted[k]) {
            own->sorted[k] = true;
            own->overlap[k] = false;
            continue;
        }
        Span *sp = (Span *)(void *)own->spans[k].data;
        qsort(sp, n, sizeof *sp, by_low);
        bool any = false;
        for (size_t i = 1; i < n && !any; ++i)
            if (sp[i].low <= sp[i - 1].high) any = true;
        if (!any) {
            own->sorted[k] = true;
            own->overlap[k] = false;
            continue;
        }
        if (n > MOST_OVERLAP) return false;
        qsort(sp, n, sizeof *sp, by_order);
        own->overlap[k] = true;
    }
    return true;
}

static bool read_codes(Bytes text, OwnMap *own)
{
    for (int k = 0; k < 4; ++k) own->mapped.sorted[k] = own->notdef.sorted[k] = true;
    Reader r = {.s = lexer(text), .own = own};
    Obj last = {0};
    bool ok = true;
    while (ok) {
        Obj v = token(&r.s);
        if (v.kind <= INVALID || word(v, "endcmap")) {
            ok = v.kind != INVALID;
            break;
        }
        if (name(last, "WMode") && v.kind == NUMBER) own->map.wmode = v.num == 1;
        else if (word(v, "usecmap") && last.kind == NAME) {
            char below[128];
            ok = plain_name(last.raw, below) && strlen(below) < sizeof own->map.usecmap_name;
            if (ok) strcpy(own->map.usecmap_name, below);
        } else if (word(v, "begincodespacerange")) ok = lengths(&r);
        else if (word(v, "begincidrange")) ok = lines(&r, "endcidrange", true, CID);
        else if (word(v, "begincidchar")) ok = lines(&r, "endcidchar", false, CID);
        else if (word(v, "beginnotdefrange")) ok = lines(&r, "endnotdefrange", true, NOTDEF);
        else if (word(v, "beginnotdefchar")) ok = lines(&r, "endnotdefchar", false, NOTDEF);
        else if (word(v, "beginbfrange")) ok = lines(&r, "endbfrange", true, BF);
        else if (word(v, "beginbfchar")) ok = lines(&r, "endbfchar", false, BF);
        last = v;
    }
    discard(&r.text);
    return ok && finalize_spans(&own->mapped) && finalize_spans(&own->notdef);
}

static bool known_from(Map *map, int i, const char *text)
{
    for (; i < MAPS && *text; ++i) {
        if (!(map->part[i] = pdf_load_builtin_cmap(NULL, text))) return false;
        text = map->part[i]->usecmap_name;
    }
    return !*text;
}
bool map_known(Map *map, const char *text) { return *text && known_from(map, 0, text); }

bool map_read(Map *map, File *file, Obj v)
{
    char text[128];
    for (int i = 0; i < MAPS; ++i) {
        if (v.kind == NAME) {
            if (plain_name(v.raw, text) && known_from(map, i, text)) return true;
            map_drop(map, NULL);
            return false;
        }
        if (v.kind != DICT) {
            map_drop(map, NULL);
            return false;
        }
        OwnMap *own = mem_zero(1, sizeof *own);
        if (!own) {
            map_drop(map, NULL);
            return false;
        }
        map->part[i] = &own->map;
        map->own[i] = own;
        Buffer data = {0};
        bool ok = decode_front(file, v, &data, 16u << 20) && data.len && read_codes(bytes(&data), own);
        discard(&data);
        if (!ok) {
            map_drop(map, NULL);
            return false;
        }
        Obj mode = get(file, v, "WMode");
        if (mode.kind == NUMBER) own->map.wmode = mode.num == 1;
        v = get(file, v, "UseCMap");
        // Without lengths of its codes a map needs one below it.
        if (!v.kind) {
            ok = *own->map.usecmap_name ? known_from(map, i + 1, own->map.usecmap_name) : own->spaces.len > 0;
            if (!ok) map_drop(map, NULL);
            return ok;
        }
    }
    map_drop(map, NULL);
    return false;
}

static bool has_codespace(Bytes text)
{
    Lexer s = lexer(text);
    for (Obj v; (v = token(&s)).kind > INVALID;)
        if (word(v, "begincodespacerange")) return true;
    return false;
}

static pdf_cmap *system_map(fz_context *ctx, const char *text)
{
    pdf_cmap *map = NULL;
    fz_var(map);
    fz_try(ctx) map = pdf_load_system_cmap(ctx, text);
    fz_catch(ctx)
    {
        fz_report_error(ctx);
        return NULL;
    }
    return map;
}

static pdf_cmap *load_map(fz_context *ctx, File *file, Obj v, int depth)
{
    char text[128];
    if (v.kind == NAME) return plain_name(v.raw, text) ? system_map(ctx, text) : NULL;
    if (v.kind != DICT || depth == MAPS) return NULL;
    Buffer data = {0};
    if (!decode_front(file, v, &data, 16u << 20) || !data.len) {
        discard(&data);
        return NULL;
    }
    const bool own_spaces = has_codespace(bytes(&data));
    Obj below = get(file, v, "UseCMap"), mode = get(file, v, "WMode");
    pdf_cmap *map = NULL, *parent = NULL;
    fz_stream *stream = NULL;
    fz_var(map);
    fz_var(parent);
    fz_var(stream);
    fz_try(ctx)
    {
        stream = fz_open_memory(ctx, data.data, data.len);
        map = pdf_load_cmap(ctx, stream);
        if (mode.kind == NUMBER) pdf_set_cmap_wmode(ctx, map, mode.num == 1);
        if (below.kind || map->usecmap_name[0]) {
            parent = below.kind ? load_map(ctx, file, below, depth + 1) : system_map(ctx, map->usecmap_name);
            if (!parent) fz_throw(ctx, FZ_ERROR_FORMAT, "missing parent of a CMap");
            // pdf_load_cmap injects a fallback 2-byte codespace when none was declared,
            // which would prevent pdf_set_usecmap from inheriting the parent codespace.
            if (!own_spaces) map->codespace_len = 0;
            pdf_set_usecmap(ctx, map, parent);
        }
    }
    fz_always(ctx)
    {
        fz_drop_stream(ctx, stream);
        pdf_drop_cmap(ctx, parent);
        discard(&data);
    }
    fz_catch(ctx)
    {
        pdf_drop_cmap(ctx, map);
        fz_report_error(ctx);
        return NULL;
    }
    return map;
}

bool map_load(Map *map, fz_context *ctx, File *file, Obj v)
{
    map_drop(map, ctx);
    if (ctx && v.kind == DICT) map->part[0] = map->loaded = load_map(ctx, file, v, 0);
    return map->part[0] != NULL;
}

void map_drop(Map *map, fz_context *ctx)
{
    if (map->loaded) pdf_drop_cmap(ctx, map->loaded);
    for (int i = 0; i < MAPS; ++i)
        if (map->own[i]) {
            discard(&map->own[i]->spaces);
            for (int k = 0; k < 4; ++k) {
                discard(&map->own[i]->mapped.spans[k]);
                discard(&map->own[i]->notdef.spans[k]);
            }
            mem_free(map->own[i]);
        }
    *map = (Map){0};
}

bool map_splits(const Map *map, bool *vertical)
{
    if (!map->part[0]) return false;
    bool any = false;
    for (int i = 0; i < MAPS && map->part[i]; ++i) {
        if (map->own[i]) {
            const Space *sp = (const Space *)(const void *)map->own[i]->spaces.data;
            size_t count = map->own[i]->spaces.len / sizeof *sp;
            for (size_t j = 0; j < count; ++j)
                if (sp[j].n < 1 || sp[j].n > 4) return false;
            if (count) any = true;
        } else {
            const pdf_cmap *m = map->part[i];
            if (m->codespace_len < 0 || (size_t)m->codespace_len > sizeof m->codespace / sizeof *m->codespace)
                return false;
            for (int j = 0; j < m->codespace_len; ++j)
                if (m->codespace[j].n < 1 || m->codespace[j].n > 4) return false;
            if (m->codespace_len) any = true;
        }
    }
    if (!any) return false;
    *vertical = map->part[0]->wmode != 0;
    return true;
}

static bool test_space(Bytes text, uint32_t low, uint32_t high, int n, bool rect, unsigned *out, int *best_prefix,
                       int *best_n)
{
    int prefix = 0;
    if (rect) {
        int lim = text.len < (size_t)n ? (int)text.len : n;
        while (prefix < lim) {
            unsigned shift = (unsigned)(8 * (n - 1 - prefix));
            Byte b = text.data[prefix];
            if (b < ((low >> shift) & 255) || b > ((high >> shift) & 255)) break;
            ++prefix;
        }
        if (prefix == n) {
            unsigned val = 0;
            for (int k = 0; k < n; ++k) val = val << 8 | text.data[k];
            *out = val;
            return true;
        }
    } else if (text.len >= (size_t)n) {
        unsigned val = 0;
        for (int k = 0; k < n; ++k) val = val << 8 | text.data[k];
        if (val >= low && val <= high) {
            *out = val;
            return true;
        }
    }
    if (prefix > *best_prefix || (prefix == *best_prefix && (*best_n == 0 || n < *best_n))) {
        *best_prefix = prefix;
        *best_n = n;
    }
    return false;
}

int map_code(const Map *map, Bytes text, unsigned *code, int *matched)
{
    if (!text.len) return 0;
    int best_prefix = -1, best_n = 0;
    for (int i = 0; i < MAPS && map->part[i]; ++i) {
        if (map->own[i]) {
            const Space *sp = (const Space *)(const void *)map->own[i]->spaces.data;
            size_t count = map->own[i]->spaces.len / sizeof *sp;
            for (size_t j = 0; j < count; ++j)
                if (test_space(text, sp[j].low, sp[j].high, sp[j].n, sp[j].rect, code, &best_prefix, &best_n)) {
                    *matched = sp[j].n;
                    return sp[j].n;
                }
        } else {
            const pdf_cmap *m = map->part[i];
            for (int j = 0; j < m->codespace_len; ++j) {
                int n = m->codespace[j].n;
                uint32_t low = m->codespace[j].low, high = m->codespace[j].high;
                if (test_space(text, low, high, n, is_rect(low, high, n), code, &best_prefix, &best_n)) {
                    *matched = n;
                    return n;
                }
            }
        }
    }
    if (!best_n) return 0;
    *code = 0;
    *matched = 0;
    return best_n <= (int)text.len ? best_n : (int)text.len;
}

// In a notdef range all codes select one replacement CID (Adobe 5014, section 5).
static int value_at(const Span *span, unsigned code, bool fixed)
{
    if (span->order & NONE_BIT) return -2;
    uint64_t val = (uint64_t)span->out + (fixed ? 0 : code - span->low);
    return val <= INT32_MAX ? (int)val : -1;
}

static int lookup_bucket(const Ranges *own, int k, unsigned code, bool fixed)
{
    const Span *sp = (const Span *)(const void *)own->spans[k].data;
    size_t n = own->spans[k].len / sizeof *sp;
    if (!n) return -1;
    if (!own->overlap[k]) {
        size_t lo = 0, hi = n;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2;
            if (sp[mid].high < code) lo = mid + 1;
            else hi = mid;
        }
        if (lo < n && code >= sp[lo].low) return value_at(&sp[lo], code, fixed);
        return -1;
    }
    for (size_t j = n; j--;) {
        if (code >= sp[j].low && code <= sp[j].high) return value_at(&sp[j], code, fixed);
    }
    return -1;
}

static int lookup_own(const Ranges *own, unsigned code, int len, bool fixed)
{
    if (len >= 1 && len <= 4) return lookup_bucket(own, len - 1, code, fixed);
    static const int order[4] = {1, 0, 2, 3};
    for (int i = 0; i < 4; ++i) {
        int v = lookup_bucket(own, order[i], code, fixed);
        if (v != -1) return v;
    }
    return -1;
}

int map_character(const Map *map, unsigned code, int len)
{
    for (int i = 0; i < MAPS && map->part[i]; ++i) {
        if (map->own[i]) {
            int v = lookup_own(&map->own[i]->mapped, code, len, false);
            if (v >= 0) return v;
            if (v == -2) return -1;
        } else {
            int v = pdf_lookup_cmap(map->part[i], code);
            if (v >= 0) return v;
        }
    }
    // A real mapping in any ancestor takes precedence over a replacement
    // in the derived map. Only encoded text has a codespace match here.
    if (len > 0) {
        for (int i = 0; i < MAPS && map->part[i]; ++i) {
            if (!map->own[i]) continue;
            int v = lookup_own(&map->own[i]->notdef, code, len, true);
            if (v >= 0) return v;
        }
    }
    return -1;
}
