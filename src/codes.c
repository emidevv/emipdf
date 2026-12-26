// SPDX-License-Identifier: AGPL-3.0-or-later
#include "codes.h"
#include "native_fitz.h"
#include <mupdf/pdf.h>
#include <string.h>

typedef struct {
    pdf_cmap map;
    uint32_t table[CODES];
} Own;
typedef struct {
    Lexer s;
    pdf_cmap *map;
    uint32_t *table;
    Buffer text;
    size_t filled;
} Reader;

// The bytes of a code, at most four, or 0.
static size_t code(Reader *r, Obj v, uint32_t *value)
{
    if (v.kind != STRING || !unquote(v, &r->text, 64) || r->text.len > 4) return 0;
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
    pdf_cmap *m = r->map;
    for (;;) {
        Obj v = token(&r->s);
        uint32_t low, high;
        if (word(v, "endcodespacerange")) return true;
        size_t n = code(r, v, &low);
        if (!n || code(r, token(&r->s), &high) != n || m->codespace_len == sizeof m->codespace / sizeof *m->codespace)
            return false;
        m->codespace[m->codespace_len].n = (int)n;
        m->codespace[m->codespace_len].low = low;
        m->codespace[m->codespace_len++].high = high;
    }
}

// Lines with a code, or the first and the last one of a range, and with what
// they stand for. A code that comes twice stands for the last. Ranges that
// cover each other over and over are quicker in the library, which splits them.
static bool lines(Reader *r, const char *end, bool range, bool unicode)
{
    enum { MOST = 16 * CODES };
    for (;;) {
        Obj v = token(&r->s);
        uint32_t low, high, out;
        size_t n;
        if (word(v, end)) return true;
        if (!code(r, v, &low)) return false;
        high = low;
        if (range && !code(r, token(&r->s), &high)) return false;
        if (low > high || high >= CODES || (r->filled += high - low + 1) > MOST) return false;
        v = token(&r->s);
        if (v.kind == ARRAY && unicode && range) {
            for (; (v = token(&r->s)).kind != RBRACKET; ++low) {
                if (low > high || !character(r, v, &out)) return false;
                r->table[low] = out + 1;
            }
            if (low <= high) return false;
            continue;
        }
        if (unicode ? !character(r, v, &out) : !natural(v, 0xffffff, &n)) return false;
        if (!unicode) out = (uint32_t)n;
        for (uint32_t i = low; i <= high; ++i) r->table[i] = out == UINT32_MAX ? 0 : out + (i - low) + 1;
    }
}

static bool read_codes(Bytes text, Own *own)
{
    Reader r = {.s = lexer(text), .map = &own->map, .table = own->table};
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
        else if (word(v, "begincidrange")) ok = lines(&r, "endcidrange", true, false);
        else if (word(v, "begincidchar")) ok = lines(&r, "endcidchar", false, false);
        else if (word(v, "beginbfrange")) ok = lines(&r, "endbfrange", true, true);
        else if (word(v, "beginbfchar")) ok = lines(&r, "endbfchar", false, true);
        last = v;
    }
    discard(&r.text);
    return ok;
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
        if (v.kind == NAME) return plain_name(v.raw, text) && known_from(map, i, text);
        if (v.kind != DICT) return false;
        Own *own = mem_zero(1, sizeof *own);
        if (!own) return false;
        map->part[i] = &own->map;
        map->table[i] = own->table;
        Buffer data = {0};
        bool ok = decode_stream(file, v, &data, 16u << 20) && data.len && read_codes(bytes(&data), own);
        discard(&data);
        if (!ok) return false;
        Obj mode = get(file, v, "WMode");
        if (mode.kind == NUMBER) own->map.wmode = mode.num == 1;
        v = get(file, v, "UseCMap");
        // Without lengths of its codes a map needs one below it.
        if (!v.kind)
            return *own->map.usecmap_name ? known_from(map, i + 1, own->map.usecmap_name) : own->map.codespace_len > 0;
    }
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
    if (!decode_stream(file, v, &data, 16u << 20) || !data.len) {
        discard(&data);
        return NULL;
    }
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
        if (map->table[i]) mem_free(map->part[i]);
    *map = (Map){0};
}

// The first part that says how long the codes are.
static pdf_cmap *splitter(const Map *map)
{
    int i = 0;
    while (i < MAPS && map->part[i] && !map->part[i]->codespace_len) ++i;
    return i < MAPS ? map->part[i] : NULL;
}

bool map_splits(const Map *map, bool *vertical)
{
    const pdf_cmap *m = splitter(map);
    if (!m || m->codespace_len < 1 || (size_t)m->codespace_len > sizeof m->codespace / sizeof *m->codespace)
        return false;
    for (int i = 0; i < m->codespace_len; ++i)
        if (m->codespace[i].n < 1 || m->codespace[i].n > 4) return false;
    *vertical = map->part[0]->wmode != 0;
    return true;
}

int map_code(const Map *map, Bytes text, unsigned *code)
{
    Byte next[4];
    size_t n = text.len < sizeof next ? text.len : sizeof next;
    memcpy(next, text.data, n);
    int used = pdf_decode_cmap(splitter(map), next, next + n, code);
    return used > 0 && (size_t)used <= n ? used : 0;
}

int map_character(const Map *map, unsigned code)
{
    int v = -1;
    for (int i = 0; v < 0 && i < MAPS && map->part[i]; ++i)
        v = !map->table[i] ? pdf_lookup_cmap(map->part[i], code) : code < CODES ? (int)map->table[i][code] - 1 : -1;
    return v;
}
