// SPDX-License-Identifier: AGPL-3.0-or-later
#include "lex.h"
#include <stdlib.h>
#include <string.h>

bool compact_code(void *state, Bytes chunk)
{
    Compact *c = state;
    Buffer *b = c->out;
    size_t i = 0;
    while (i < chunk.len && !c->verbatim) {
        size_t start = i;
        while (i < chunk.len && !white(chunk.data[i])) {
            Byte v = chunk.data[i];
            if (v == '(' || v == '<' || v == '%' || v == 'B') {
                c->verbatim = true;
                break;
            }
            ++i;
        }
        if (i > start && !append(b, chunk.data + start, i - start, c->limit)) return false;
        if (i == chunk.len || c->verbatim) break;
        if (b->len && !white(b->data[b->len - 1]) && !append(b, " ", 1, c->limit)) return false;
        // Skip a machine word at a time for long runs of equal padding.
        while (i < chunk.len && white(chunk.data[i])) {
            uint64_t same = UINT64_C(0x0101010101010101) * chunk.data[i++];
            while (chunk.len - i >= 8) {
                uint64_t word8;
                memcpy(&word8, chunk.data + i, 8);
                if (word8 != same) break;
                i += 8;
            }
        }
    }
    return i == chunk.len || append(b, chunk.data + i, chunk.len - i, c->limit);
}

_Thread_local Recall recall_large;

static int hexval(Byte c)
{
    if (digit(c)) return c - '0';
    c |= 32;
    return c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
}

static Obj decimal(Lexer *s)
{
    const Byte *a = s->p, *p = a;
    bool neg = *p == '-';
    if (neg || *p == '+') ++p;
    const Byte *start = p;
    uint64_t value = 0;
    while (p < s->end && digit(*p)) value = value * 10 + (*p++ - '0');
    bool integral = p == s->end || *p != '.';
    unsigned frac = 0;
    if (!integral) {
        const Byte *point = ++p;
        while (p < s->end && digit(*p)) value = value * 10 + (*p++ - '0');
        frac = (unsigned)(p - point);
    }
    size_t length = (size_t)(p - a);
    // A point alone is a zero, and nobody needs the hundredth decimal.
    bool lone = !integral && p == a + 1, exact = length > 96 && !integral && length - frac < 64;
    if ((p == start + !integral && !lone) || (p < s->end && !delim(*p)) || (length > 96 && !exact)) {
        s->p = s->end;
        return (Obj){.kind = INVALID};
    }
    double v;
    if (p - start <= 15) {
        static const double scale[16] = {1,   10,  100,  1000, 1e4,  1e5,  1e6,  1e7,
                                         1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15};
        v = (double)value / scale[frac];
        if (neg) v = -v;
    } else {
        char buf[97];
        if (length > 96) length = 96;
        memcpy(buf, a, length);
        buf[length] = 0;
        v = strtod(buf, NULL);
        if (!isfinite(v)) return (Obj){.kind = INVALID};
    }
    s->p = p;
    return (Obj){.raw = {a, (size_t)(p - a)}, .num = v, .kind = NUMBER, .integer = integral};
}

Obj token(Lexer *s)
{
    spaces(s);
    if (s->p == s->end) return (Obj){0};
    const Byte *a = s->p;
    Byte c = *a;
    if (digit(c) || c == '.' || c == '-' || c == '+') return decimal(s);
    ++s->p;
    Kind k;
    switch (c) {
    case '<':
        if (s->p < s->end && *s->p == '<') {
            ++s->p;
            k = DICT;
            break;
        }
        while (s->p < s->end && *s->p != '>') ++s->p;
        if (s->p == s->end) return (Obj){.kind = INVALID};
        ++s->p;
        k = STRING;
        break;
    case '>':
        if (s->p == s->end || *s->p != '>') return (Obj){.kind = INVALID};
        ++s->p;
        k = RDICT;
        break;
    case '(': {
        int depth = 1;
        while (s->p < s->end && depth) {
            Byte ch = *s->p++;
            if (ch == '\\' && s->p < s->end) ++s->p;
            else if (ch == '(') {
                if (++depth > 256) return (Obj){.kind = INVALID};
            } else if (ch == ')') --depth;
        }
        if (depth) return (Obj){.kind = INVALID};
        k = STRING;
        break;
    }
    case '[': k = ARRAY; break;
    case ']': k = RBRACKET; break;
    case '{': k = PROC; break;
    case '}': k = RPROC; break;
    case ')': return (Obj){.kind = INVALID};
    default:
        k = c == '/' ? NAME : KEYWORD;
        while (s->p < s->end && !delim(*s->p)) ++s->p;
        if (s->p - a > 4096) return (Obj){.kind = INVALID};
    }
    return (Obj){.raw = {a, (size_t)(s->p - a)}, .kind = k};
}

bool natural(Obj v, size_t maximum, size_t *n)
{
    if (v.kind != NUMBER || !v.integer || v.num < 0 || v.num > 9007199254740991.0 || v.num > (double)maximum)
        return false;
    *n = (size_t)v.num;
    return true;
}

bool word(Obj v, const char *literal)
{ return v.kind == KEYWORD && v.raw.len == strlen(literal) && !memcmp(v.raw.data, literal, v.raw.len); }

// A row of plain numbers inside an array that somebody passes over: the widths of a font.
static inline void pass_numbers(Lexer *s)
{
    enum { SHORT = 64 };  // decimal() takes all of these
    for (const Byte *p = s->p, *q = p; q < s->end && digit(*q); q = s->p = p) {
        while (q < s->end && digit(*q)) ++q;
        if (q < s->end && *q == '.') do
                ++q;
            while (q < s->end && digit(*q));
        if (q == s->end || !white(*q) || q - p > SHORT) return;
        p = q + 1;
    }
}

// In a row of numbers another one follows the next. "12 0 R" is not among them.
static inline bool in_row(Lexer s)
{
    while (s.p < s.end && digit(*s.p)) ++s.p;
    if (s.p == s.end || !white(*s.p)) return s.p == s.end || *s.p != '%';
    while (s.p < s.end && white(*s.p)) ++s.p;
    return s.p == s.end || (*s.p != 'R' && *s.p != '%');
}

Obj object(Lexer *s)
{
    Obj v = token(s);
    if (v.kind == ARRAY || v.kind == DICT) {
        Byte close[64];
        int n = 1;
        bool large = false;
        close[0] = v.kind == ARRAY ? RBRACKET : RDICT;
        while (n) {
            if (!large && s->p - v.raw.data >= LARGE && recall_large.extent) {
                large = true;
                const Byte *end = recall_large.extent(recall_large.owner, v.raw.data, NULL);
                if (end && end <= s->end) {
                    s->p = end;
                    large = false;
                    break;
                }
            }
            if (close[n - 1] == RBRACKET) pass_numbers(s);
            Obj t = token(s);
            if (t.kind <= INVALID) return (Obj){.kind = INVALID};
            if (t.kind == RBRACKET || t.kind == RDICT) {
                if (close[--n] != t.kind) return (Obj){.kind = INVALID};
            } else if (t.kind == ARRAY || t.kind == DICT) {
                if (n == 64) return (Obj){.kind = INVALID};
                close[n++] = t.kind == ARRAY ? RBRACKET : RDICT;
            }
        }
        v.raw.len = (size_t)(s->p - v.raw.data);
        if (large) (void)recall_large.extent(recall_large.owner, v.raw.data, s->p);
    } else if (v.kind == NUMBER && v.integer && v.num >= 1 && v.num <= 2147483647.0) {
        Lexer q = *s;
        spaces(&q);
        if (q.p < q.end && digit(*q.p) && !in_row(q)) {
            size_t generation;
            if (natural(token(&q), 65535, &generation) && word(token(&q), "R")) {
                v.kind = REF;
                v.id = (int)v.num;
                v.generation = (uint16_t)generation;
                v.raw.len = (size_t)(q.p - v.raw.data);
                *s = q;
            }
        }
    }
    return v;
}

Lexer elements(Obj v)
{
    int k = v.kind == DICT ? 2 : 1;
    if ((v.kind != DICT && v.kind != ARRAY && v.kind != STRING) || v.raw.len < (size_t)2 * k) return (Lexer){0};
    return (Lexer){v.raw.data + k, v.raw.data + v.raw.len - k};
}

Obj next_key(Lexer *s)
{
    // A blank that a name should have written as #20 leaves a word behind the value,
    // as in /BaseFont /Arial,Unicode MS. Such words mean nothing.
    Obj k;
    do k = token(s);
    while (k.kind == KEYWORD || k.kind == NUMBER);
    return k;
}

static int read_name(Lexer *s)
{
    if (s->p == s->end) return -1;
    int c = *s->p++;
    if (c == '#') {
        if (s->end - s->p < 2) return -2;
        int a = hexval(*s->p++), b = hexval(*s->p++);
        if (a < 0 || b < 0) return -2;
        c = 16 * a + b;
    }
    return c ? c : -2;
}

bool name(Obj v, const char *literal)
{
    if (v.kind != NAME) return false;
    Lexer s = lexer(v.raw);
    ++s.p;
    while (*literal)
        if (read_name(&s) != (unsigned char)*literal++) return false;
    return s.p == s.end;
}

static uint64_t hash_byte(uint64_t h, unsigned c)
{
    h = (h ^ c) * UINT64_C(0x9e3779b97f4a7c15);
    return h ^ h >> 32;
}

uint64_t name_hash(Obj v, uint64_t seed)
{
    if (v.kind != NAME || !v.raw.len) return 0;
    Lexer s = lexer(v.raw);
    ++s.p;
    uint64_t h = seed;
    while (s.p < s.end) {
        int c = read_name(&s);
        if (c < 0) return 0;
        h = hash_byte(h, (unsigned)c);
    }
    return h ? h : 1;
}

uint64_t text_hash(const char *literal, uint64_t seed)
{
    uint64_t h = seed;
    while (*literal) h = hash_byte(h, (unsigned char)*literal++);
    return h ? h : 1;
}

bool same_name(Obj v, Obj key)
{
    if (v.kind != NAME || key.kind != NAME) return false;
    Lexer a = lexer(v.raw), b = lexer(key.raw);
    ++a.p;
    ++b.p;
    for (;;) {
        int x = read_name(&a), y = read_name(&b);
        if (x != y || x == -2) return false;
        if (x == -1) return true;
    }
}

const char *plain_name(Bytes raw, char text[128])
{
    size_t n = 0;
    for (size_t i = 1; i < raw.len; ++i) {
        unsigned c = raw.data[i];
        if (c == '#' && i + 2 < raw.len) {
            char hex[3] = {(char)raw.data[i + 1], (char)raw.data[i + 2], 0}, *end;
            c = (unsigned)strtoul(hex, &end, 16);
            if (*end || !c) return NULL;
            i += 2;
        }
        if (n == 127) return NULL;
        text[n++] = (char)c;
    }
    text[n] = 0;
    return n ? text : NULL;
}

bool unquote(Obj v, Buffer *out, size_t limit)
{
    if (v.kind != STRING || v.raw.len < 2 || !reserve(out, v.raw.len, limit)) return false;
    Lexer s = elements(v);
    out->len = 0;
    if (v.raw.data[0] == '<') {
        int high = -1;
        while (s.p < s.end) {
            Byte c = *s.p++;
            if (white(c)) continue;
            int x = hexval(c);
            if (x < 0) return false;
            if (high < 0) high = 16 * x;
            else {
                out->data[out->len++] = (Byte)(high + x);
                high = -1;
            }
        }
        if (high >= 0) out->data[out->len++] = (Byte)high;
    } else
        while (s.p < s.end) {
            Byte c = *s.p++;
            if (c == '\\') {
                if (s.p == s.end) return false;
                c = *s.p++;
                switch (c) {
                case '\r':
                    if (s.p < s.end && *s.p == '\n') ++s.p;
                    continue;
                case '\n': continue;
                case 'n': c = '\n'; break;
                case 'r': c = '\r'; break;
                case 't': c = '\t'; break;
                case 'b': c = '\b'; break;
                case 'f': c = '\f'; break;
                default:
                    if (c >= '0' && c <= '7') {
                        c -= '0';
                        for (int i = 0; i < 2 && s.p < s.end && *s.p >= '0' && *s.p <= '7'; ++i)
                            c = (Byte)(8 * c + (*s.p++ - '0'));
                    }
                }
            } else if (c == '\r') {
                if (s.p < s.end && *s.p == '\n') ++s.p;
                c = '\n';
            }
            out->data[out->len++] = c;
        }
    return true;
}

static Obj find_key(Obj dict, const char *key, Obj other)
{
    if (dict.kind != DICT) return (Obj){0};
    Obj found;
    if (dict.raw.len >= LARGE && recall_large.find && recall_large.find(recall_large.owner, dict, key, other, &found))
        return found;
    Lexer s = elements(dict);
    while (s.p < s.end) {
        Obj k = next_key(&s);
        if (k.kind == END) break;
        if (k.kind != NAME) return (Obj){.kind = INVALID};
        Obj v = object(&s);
        if (v.kind <= INVALID) return (Obj){.kind = INVALID};
        if (key ? name(k, key) : same_name(k, other)) return v;
    }
    return (Obj){0};
}

_Thread_local FieldIndex active_fields;
Obj field(Obj dict, const char *key)
{
    Obj v;
    if (dict.kind == DICT && active_fields.lookup && active_fields.lookup(active_fields.context, dict, key, &v))
        return v;
    return find_key(dict, key, (Obj){0});
}
Obj named_field(Obj dict, Obj key) { return find_key(dict, NULL, key); }

Obj item(Obj array, int index)
{
    if (array.kind != ARRAY || index < 0) return (Obj){0};
    Lexer s = elements(array);
    for (;;) {
        Obj v = object(&s);
        if (!index-- || v.kind <= INVALID) return v;
    }
}

bool numbers(Obj array, double *out, int count)
{
    if (array.kind != ARRAY) return false;
    Lexer s = elements(array);
    for (int i = 0; i < count; ++i) {
        Obj v = token(&s);
        if (v.kind != NUMBER) return false;
        out[i] = v.num;
    }
    return token(&s).kind == END;
}
