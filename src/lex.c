// SPDX-License-Identifier: AGPL-3.0-or-later
#include "lex.h"
#include <limits.h>
#include <stdlib.h>
#include <string.h>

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
    const bool neg = *p == '-';
    // For viewers two minus signs are one, and a sign or a point alone is a zero.
    if (*p == '+') ++p;
    else while (p < s->end && *p == '-') ++p;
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
    size_t length = (size_t)(p - start);
    // Nobody needs the hundredth decimal.
    bool exact = length > 96 && !integral && length - frac < 64;
    // Viewers pass over a minus sign inside of a number and what follows it, as in 0.00-35.
    const Byte *to = p;
    if (p < s->end && *p == '-' && p > start + !integral)
        while (to < s->end && (digit(*to) || *to == '-')) ++to;
    if ((to < s->end && !delim(*to)) || (length > 96 && !exact)) {
        // What only begins like a number, as 1e-05 and 1.2.3, is a word like others.
        while (to < s->end && !delim(*to)) ++to;
        s->p = to;
        return (Obj){.raw = {a, (size_t)(to - a)}, .kind = to - a > 4096 ? INVALID : KEYWORD};
    }
    double v;
    if (length <= 15) {
        static const double scale[16] = {1,   10,  100,  1000, 1e4,  1e5,  1e6,  1e7,
                                         1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15};
        v = (double)value / scale[frac];
    } else {
        char buf[97];
        if (length > 96) length = 96;
        memcpy(buf, start, length);
        buf[length] = 0;
        v = strtod(buf, NULL);
    }
    s->p = to;
    return (Obj){.raw = {a, (size_t)(to - a)}, .num = neg ? -v : v, .kind = NUMBER, .integer = integral};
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
        size_t depth = 1;
        while (s->p < s->end && depth) {
            Byte ch = *s->p++;
            if (ch == '\\' && s->p < s->end) ++s->p;
            else if (ch == '(') ++depth;
            else if (ch == ')') --depth;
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
        if (k == KEYWORD && s->p - a > 4096) return (Obj){.kind = INVALID};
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

// Numbers and references before end inside an array that somebody passes over, as far as token() has nothing
// to say against them: all bytes are digits, white space or R, no R follows a digit, and no number is long.
static inline void pass_references(Lexer *s, const Byte *end)
{
    typedef Byte Row __attribute__((vector_size(32)));
    typedef uint64_t Test __attribute__((vector_size(32)));
    const Byte *p = s->p;
    if (p == s->end || !digit(*p)) return;
    for (; end - p > (ptrdiff_t)sizeof(Row); p += sizeof(Row)) {
        Row now, next;
        memcpy(&now, p, sizeof now);
        memcpy(&next, p + 1, sizeof next);
        const Row figure = (Row)((Row)(now - '0') < 10), space = (Row)((now == ' ') | (now == '\n') | (now == '\r'));
        const Test good = (Test)((figure & ~(Row)(next == 'R')) | space | (Row)(now == 'R')), gap = (Test)space;
        if (~(good[0] & good[1] & good[2] & good[3]) || !(gap[0] | gap[1] | gap[2] | gap[3])) break;
    }
    if (p == s->p) return;
    while (!white(p[-1])) --p;
    s->p = p;
}

// A row of plain numbers before end inside an array that somebody passes over: the widths of a font.
static inline void pass_numbers(Lexer *s, const Byte *end)
{
    enum { SHORT = 64 };  // decimal() takes all of these
    for (const Byte *p = s->p, *q = p; q < end && digit(*q); q = s->p = p) {
        while (q < end && digit(*q)) ++q;
        if (q < end && *q == '.') do
                ++q;
            while (q < end && digit(*q));
        if (q == end || !white(*q) || q - p > SHORT) return;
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
    enum { DEEP = 1 << 17 };
    Obj v = token(s);
    if (v.kind == ARRAY || v.kind == DICT) {
        uint64_t lists[DEEP / 64];  // one bit for every level: an array or not
        int n = 1;
        bool large = false, list = v.kind == ARRAY;
        lists[0] = list;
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
            if (list) {
                // Somebody may know where a large one ends and is asked above. Do not pass over all of it before.
                const bool ask = !large && recall_large.extent && s->end - v.raw.data > LARGE;
                const Byte *end = ask ? v.raw.data + LARGE : s->end;
                while (s->p < s->end && white(*s->p)) ++s->p;
                pass_references(s, end);
                pass_numbers(s, end);
            }
            Obj t = token(s);
            if (t.kind <= INVALID) return (Obj){.kind = INVALID};
            if (t.kind == RBRACKET || t.kind == RDICT) {
                if (list != (t.kind == RBRACKET)) return (Obj){.kind = INVALID};
                if (--n) list = lists[(n - 1) / 64] >> ((n - 1) % 64) & 1;
            } else if (t.kind == ARRAY || t.kind == DICT) {
                if (n == DEEP) return (Obj){.kind = INVALID};
                list = t.kind == ARRAY;
                if (n % 64 == 0) lists[n / 64] = 0;
                lists[n / 64] = (lists[n / 64] & ~(UINT64_C(1) << (n % 64))) | (uint64_t)list << (n % 64);
                ++n;
            }
        }
        v.raw.len = (size_t)(s->p - v.raw.data);
        if (large) (void)recall_large.extent(recall_large.owner, v.raw.data, s->p);
    } else if (v.kind == NUMBER && v.integer) {
        Lexer q = *s;
        spaces(&q);
        if (q.p < q.end && digit(*q.p) && !in_row(q)) {
            const Obj generation = token(&q);
            if (generation.kind == NUMBER && generation.integer && word(token(&q), "R")) {
                // No file has an object 0 or one beyond these limits. It stands for null.
                const bool there = v.num >= 1 && v.num <= INT_MAX && generation.num <= 65535;
                v.kind = REF;
                v.id = there ? (int)v.num : 0;
                v.generation = there ? (uint16_t)generation.num : 0;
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

// The next character, or -1 at the end. A # that no number follows is one itself.
static int read_name(Lexer *s)
{
    if (s->p == s->end) return -1;
    const int c = *s->p++;
    if (c != '#' || s->end - s->p < 2) return c;
    const int a = hexval(s->p[0]), b = hexval(s->p[1]);
    if (a < 0 || b < 0 || !(a | b)) return c;
    s->p += 2;
    return 16 * a + b;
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
    while (s.p < s.end) h = hash_byte(h, (unsigned)read_name(&s));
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
        const int x = read_name(&a), y = read_name(&b);
        if (x != y) return false;
        if (x < 0) return true;
    }
}

const char *plain_name(Bytes raw, char text[128])
{
    size_t n = 0;
    Lexer s = lexer(raw);
    if (raw.len) ++s.p;
    for (int c; (c = read_name(&s)) >= 0;) {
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
            // Whatever is no digit is passed over.
            const int x = hexval(c);
            if (x < 0) continue;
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

// Whether the same name can follow in these bytes.
static bool again(Lexer s, Obj key)
{
    if (s.p == s.end || memchr(s.p, '#', (size_t)(s.end - s.p)) || memchr(key.raw.data, '#', key.raw.len)) return true;
    for (const Byte *p = s.p; (size_t)(s.end - p) >= key.raw.len; ++p) {
        p = memchr(p, '/', (size_t)(s.end - p) - key.raw.len + 1);
        if (!p) return false;
        if (!memcmp(p, key.raw.data, key.raw.len)) return true;
    }
    return false;
}

// The last of equal keys counts, as in most viewers.
static Obj find_key(Obj dict, const char *key, Obj other)
{
    if (dict.kind != DICT) return (Obj){0};
    Obj found = {0};
    if (dict.raw.len >= LARGE && recall_large.find && recall_large.find(recall_large.owner, dict, key, other, &found))
        return found;
    Lexer s = elements(dict);
    while (s.p < s.end) {
        Obj k = next_key(&s);
        if (k.kind == END) break;
        if (k.kind != NAME) return (Obj){.kind = INVALID};
        Obj v = object(&s);
        if (v.kind <= INVALID) return (Obj){.kind = INVALID};
        if (!(key ? name(k, key) : same_name(k, other))) continue;
        found = v;
        if (!again(s, k)) break;
    }
    return found;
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
