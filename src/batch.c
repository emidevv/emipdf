// SPDX-License-Identifier: AGPL-3.0-or-later
// The program reader restricts predictors to eight-bit components
// and normally expands form paths before their placement is known.
// For image runs and neutral top-level form wrappers the batch owner
// has both the stream parameters and the final transform.
#include "batch.h"
#include "mark.h"
#include "coverage.h"
#include "layout.h"
#include "micro.h"
#include "decimal.h"
#include "text.h"
#include "flate.h"
#include "filters.h"
#include <string.h>

enum { MAX_SIDES = CELL_EDGES, TILE = 32, MAX_PIECES = 1024 };

// Private batch kind for groups of independently saved image placements.
// They leave both the text and graphics state untouched.
#define RASTERS ((BatchKind)(LABELS + 1))
#define FORM_RUN ((BatchKind)(LABELS + 2))

// The standalone batch and lexer tests omit the program interpreter
// and display list painter. Only a full renderer can promote a form.
#if defined(__APPLE__)
#define OPTIONAL __attribute__((weak_import))
#else
#define OPTIONAL __attribute__((weak))
#endif
extern bool interpret(Scene *, File *, FontCache **, const Page *, FormCache **, bool, bool, Painter) OPTIONAL;
extern void scene_free(Scene *) OPTIONAL;
extern bool place(List *, const Program *, Matrix, Box) OPTIONAL;
extern bool paint_over(Pool *, Frame *, const Placed *, int, bool, const Byte *) OPTIONAL;
extern bool stroke_outline(Builder *, Path, Matrix, Pen, double) OPTIONAL;
extern bool sweep_preferred(const Placed *) OPTIONAL;
extern bool sweep_fill(Pool *, Frame *, const Placed *) OPTIONAL;
#undef OPTIONAL

// A lone form invocation can wrap an arbitrarily large drawing. Its
// outer program must be neutral and the invocation must be complete.
static Obj invocation(Lexer s, Matrix *outer)
{
    Obj first = token(&s);
    bool saved = word(first, "q");
    Obj key = saved ? token(&s) : first;
    *outer = IDENTITY;
    if (saved && key.kind == NUMBER) {
        double v[6] = {key.num};
        for (int i = 1; i < 6; ++i) {
            Obj next = token(&s);
            if (next.kind != NUMBER) return (Obj){0};
            v[i] = next.num;
        }
        *outer = (Matrix){v[0], v[1], v[2], v[3], v[4], v[5]};
        if (!matrix_ok(*outer) || !word(token(&s), "cm")) return (Obj){0};
        key = token(&s);
    }
    if (key.kind == NAME && word(token(&s), "Do") && (!saved || word(token(&s), "Q")) && !token(&s).kind) return key;
    return (Obj){0};
}

// Treat a saved fill-and-stroke as one mark. With stroke opacity the
// stroke shape knocks out the fill even where the stroke is transparent.
// Every used color must be explicit because the inherited colors
// are private to the interpreter. A saved path may also use just a
// stroke or fill with line or opacity parameters supplied by gs.
#define COMBINED ((BatchKind)(LABELS + 3))
#define SOLID_PAGE ((BatchKind)(LABELS + 4))
#define DECODED_TEXT ((BatchKind)(LABELS + 5))
typedef struct {
    Color color[2];
    double opacity[2];
    Matrix m;
    Pen pen;
    Builder path;
    unsigned paint;
    bool even;
} Combined;

static bool set_pattern(Arena *arena, Pen *pen, Obj pattern, Obj phase)
{
    if (pattern.kind != ARRAY || phase.kind != NUMBER || phase.num < 0 || phase.num > 1e20) return false;
    Lexer cursor = elements(pattern);
    double length[128], cycle = 0, on = 0;
    int n = 0;
    for (;;) {
        Obj v = token(&cursor);
        if (!v.kind) break;
        if (n >= 128 || v.kind != NUMBER || v.num < 0 || v.num > 1e15) return false;
        if (!(n & 1)) on += v.num;
        length[n++] = v.num;
        cycle += v.num;
    }
    if (!n) {
        pen->dash = NULL;
        return true;
    }
    if (cycle < 1e-12) return false;
    Dash *d = take(arena, 1, sizeof *d + n * sizeof(double));
    if (!d) return false;
    d->period = cycle * ((n & 1) + 1);
    d->n = n;
    d->phase = fmod(phase.num, d->period);
    d->duty = n & 1 ? .5 : on / cycle;
    memcpy(d->lengths, length, n * sizeof(double));
    pen->dash = d;
    return true;
}

static bool pen_value(Pen *pen, Obj key, double x)
{
    if (!(x >= 0 && x < 1e12)) return false;
    if (word(key, "w") || name(key, "LW")) pen->width = x;
    else if (word(key, "M") || name(key, "ML")) {
        if (x < 1 || x > 1e5) return false;
        pen->miter = x;
    } else {
        if (x > 2 || x != floor(x)) return false;
        if (word(key, "j") || name(key, "LJ")) pen->join = (int)x;
        else if (word(key, "J") || name(key, "LC")) pen->cap = (int)x;
        else return false;
    }
    return true;
}

static bool saved_state(Combined *g, Scene *scene, Obj key)
{
    File *file = scene->file;
    Obj state = resource(file, scene->page.resources, "ExtGState", key);
    if (state.kind != DICT) return false;
    Lexer s = elements(state);
    for (;;) {
        Obj k = token(&s);
        if (!k.kind) return true;
        Obj v = resolve(file, object(&s));
        if (k.kind != NAME || !v.kind) return false;
        if (name(k, "Type") || (name(k, "BM") && name(v, "Normal"))) continue;
        if (name(k, "D")) {
            if (v.kind != ARRAY || !set_pattern(&scene->arena, &g->pen, item(v, 0), item(v, 1))) return false;
        } else if (v.kind != NUMBER) return false;
        else if (name(k, "ca") || name(k, "CA")) {
            if (v.num < 0 || v.num > 1) return false;
            g->opacity[name(k, "CA")] = v.num;
        } else if (!pen_value(&g->pen, k, v.num)) return false;
    }
}

static bool compound_path(Lexer *s, Scene *scene, Combined *g)
{
    if (!word(token(s), "q")) return false;
    Obj a[6];
    int n = 0, colors = 0;
    bool gs = false;
    Builder *path = &g->path;
    for (int i = 0; i < 4096; ++i) {
        Obj op = object(s);
        if (op.kind != KEYWORD) {
            if (n == 6 || (op.kind != NUMBER && op.kind != ARRAY && op.kind != NAME)) return false;
            a[n++] = op;
            continue;
        }
        int count = n;
        n = 0;
        if (word(op, "gs")) {
            if (path->n || count != 1 || a[0].kind != NAME || (scene && !saved_state(g, scene, a[0]))) return false;
            gs = true;
            continue;
        }
        if (word(op, "d")) return false;
        double x[6];
        for (int j = 0; j < count; ++j) {
            if (a[j].kind != NUMBER || fabs(a[j].num) > 1e12) return false;
            x[j] = a[j].num;
        }
        if (count == 2 && (word(op, "m") || word(op, "l"))) {
            if (!vertex(path, word(op, "m") ? MOVE : LINE, x[0], x[1])) return false;
        } else if (count == 4 && word(op, "re")) {
            if (!rectangle(path, x[0], x[1], x[2], x[3])) return false;
        } else if (!count && word(op, "h")) {
            if (!close_path(path)) return false;
        } else if (count == 6 && word(op, "c")) {
            if (!cubic(path, (Point){x[0], x[1]}, (Point){x[2], x[3]}, (Point){x[4], x[5]})) return false;
        } else if (count == 4 && path->n && (word(op, "v") || word(op, "y"))) {
            Point u = {x[0], x[1]}, v = {x[2], x[3]};
            if (!cubic(path, word(op, "v") ? path->v[path->n - 1].p : u, word(op, "v") ? u : v, v)) return false;
        } else if (!count && path->n) {
            if (word(op, "B") || word(op, "b") || word(op, "B*") || word(op, "b*")) g->paint = 3;
            else if (word(op, "S") || word(op, "s")) g->paint = 2;
            else if (word(op, "F") || word(op, "f") || word(op, "f*")) g->paint = 1;
            else return false;
            if ((*op.raw.data == 'b' || *op.raw.data == 's') && !close_path(path)) return false;
            g->even = op.raw.len == 2;
            return gs && ((unsigned)colors & g->paint) == g->paint && word(token(s), "Q");
        } else if (path->n) return false;
        else if (count == 6 && word(op, "cm")) {
            g->m = concat(g->m, (Matrix){x[0], x[1], x[2], x[3], x[4], x[5]});
            if (!matrix_ok(g->m)) return false;
        } else if ((count == 3 && (word(op, "rg") || word(op, "RG"))) ||
                   (count == 1 && (word(op, "g") || word(op, "G")))) {
            int stroke = word(op, "RG") || word(op, "G");
            for (int k = 0; k < count; ++k)
                if (x[k] < 0 || x[k] > 1) return false;
            g->color[stroke] = (Color){x[0], x[count / 2], x[count - 1]};
            colors |= 1 << stroke;
        } else if (count != 1 || !pen_value(&g->pen, op, x[0])) return false;
    }
    return false;
}

static bool compound_probe(Batch *batch, Lexer *input, Matrix m, Pen pen)
{
    Lexer s = *input;
    // Keep probes bounded even for a q surrounding the entire page.
    if (!paint_over) return false;
    if (s.end - s.p > (1 << 20)) s.end = s.p + (1 << 20);
    Combined g = {.m = m, .pen = pen};
    bool ok = compound_path(&s, NULL, &g);
    // Each pixel is sampled up to 25 times for both marks. The ordinary way
    // is cheaper for all but small ones, and for long curves or curves under a
    // wide pen, which are cut into a great many pieces at that scale.
    Box b = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    Point last = {0};
    double length = 0;
    bool curved = false;
    for (int i = 0; ok && i < g.path.n; ++i) {
        curved |= g.path.v[i].verb == CURVE;
        Point v = map(g.m, g.path.v[i].p.x, g.path.v[i].p.y);
        if (i) length += fabs(v.x - last.x) + fabs(v.y - last.y);
        last = v;
        b = (Box){fmin(b.x0, v.x), fmin(b.y0, v.y), fmax(b.x1, v.x), fmax(b.y1, v.y)};
    }
    clear_path(&g.path);
    double pad = g.paint & 2 ? g.pen.width * (fabs(g.m.a) + fabs(g.m.b) + fabs(g.m.c) + fabs(g.m.d)) : 0;
    if (!ok || !((b.x1 - b.x0 + pad) * (b.y1 - b.y0 + pad) < (1 << 12)) || (curved && (pad > 8 || !(length < 1024))) ||
        (s.p < input->end && !delim(*s.p)))
        return false;
    s.end = input->end;
    *batch = (Batch){.kind = COMBINED, .code = {input->p, (size_t)(s.p - input->p)}};
    *input = s;
    return true;
}

static bool image_record(Lexer *s, Matrix base, Obj *key, Matrix *m)
{
    if (!word(token(s), "q")) return false;
    double v[6];
    for (int i = 0; i < 6; ++i) {
        Obj o = token(s);
        if (o.kind != NUMBER) return false;
        v[i] = o.num;
    }
    *m = concat(base, (Matrix){v[0], v[1], v[2], v[3], v[4], v[5]});
    if (!matrix_ok(*m) || !axial(*m) || !word(token(s), "cm")) return false;
    *key = token(s);
    return key->kind == NAME && word(token(s), "Do") && word(token(s), "Q");
}
typedef struct {
    Point p[MAX_SIDES + 4];
    int n;
} Polygon;
typedef struct {
    Matrix text;
    double size;
    Bytes string;
    Obj name;
} Label;
typedef struct {
    Polygon shape;
    Color color;
    Label label;
} Record;

static inline bool equal(Point a, Point b) { return a.x == b.x && a.y == b.y; }

static inline bool coordinate(Lexer *s, double *value)
{
    if (quick_number(s, value)) return true;
    Obj v = token(s);
    if (v.kind != NUMBER || fabs(v.num) > 1e15) return false;
    *value = v.num;
    return true;
}

static inline bool pair(Lexer *s, Point *p)
{
    Lexer q = *s;
    if (quick_pair(&q, &p->x, &p->y)) {
        *s = q;
        return true;
    }
    return coordinate(s, &p->x) && coordinate(s, &p->y);
}

static inline bool kw(Lexer *s, const char *name, int n)
{
    spaces(s);
    if (s->end - s->p < n || memcmp(s->p, name, (size_t)n) || (s->end - s->p > n && !delim(s->p[n]))) return false;
    s->p += n;
    return true;
}

static inline bool subpath(Lexer *s, Polygon *poly, bool closed)
{
    Point *p = poly->p;
    if (!pair(s, p)) return false;
    if (!kw(s, "m", 1)) {
        Point wh;
        if (!pair(s, &wh) || !kw(s, "re", 2)) return false;
        p[1] = (Point){p[0].x + wh.x, p[0].y};
        p[2] = (Point){p[1].x, p[0].y + wh.y};
        p[3] = (Point){p[0].x, p[2].y};
        poly->n = 4;
        return true;
    }
    int n = 1;
    for (;;) {
        spaces(s);
        if (s->p == s->end) return false;
        if (*s->p == 'h' || (!closed && (*s->p == 'f' || *s->p == 'F'))) {
            if (*s->p == 'h' && !quick_op(s, 'h')) return false;
            if (n > 1 && equal(p[n - 1], p[0])) --n;
            poly->n = n;
            return n >= 3;
        }
        Point a, b, c;
        if (n >= MAX_SIDES || !pair(s, &a)) return false;
        if (kw(s, "l", 1)) {
            p[n++] = a;
            continue;
        }
        if (!pair(s, &b)) return false;
        Point prev = p[n - 1];
        // Straight cubic curves can be expressed with any of c, v, y.
        if (kw(s, "v", 1) || kw(s, "y", 1)) {
            if (!equal(a, b) && !equal(a, prev)) return false;
            p[n++] = b;
        } else {
            if (!pair(s, &c) || !kw(s, "c", 1) ||
                !((equal(a, prev) && (equal(b, c) || equal(b, prev))) || (equal(a, c) && equal(b, c))))
                return false;
            p[n++] = c;
        }
    }
}

// A stroke can include a lone move, an open polyline or a curve
// among its rectangles. End an open contour at the next move or re,
// without consuming that command. Keep controls and caps for the
// ordinary stroke renderer when reconstructing the path.
static bool other_contour(Lexer *s, Builder *b)
{
    Point prev;
    if (!pair(s, &prev) || !kw(s, "m", 1) || (b && !vertex(b, MOVE, prev.x, prev.y))) return false;
    for (int i = 0; i < 4096; ++i) {
        if (!spaces(s)) return false;
        if (s->p == s->end) return true;
        if (kw(s, "h", 1)) return !b || close_path(b);
        Lexer q = *s;
        Point u, v, w;
        if (!pair(&q, &u)) return false;
        if (kw(&q, "m", 1)) return true;
        if (kw(&q, "l", 1)) {
            if (b && !vertex(b, LINE, u.x, u.y)) return false;
            prev = u;
        } else {
            if (!pair(&q, &v)) return false;
            if (kw(&q, "re", 2)) return true;
            if (kw(&q, "v", 1)) {
                w = v;
                v = u;
                u = prev;
            } else if (kw(&q, "y", 1)) w = v;
            else if (!pair(&q, &w) || !kw(&q, "c", 1)) return false;
            if (b && !cubic(b, u, v, w)) return false;
            prev = w;
        }
        *s = q;
    }
    return false;
}

static inline bool rgb(Lexer *s, Color *color, bool initialized)
{
    spaces(s);
    if (s->p < s->end && *s->p == '/') {
        if (!kw(s, "/DeviceRGB", 10) || !kw(s, "cs", 2)) return false;
        initialized = true;
    }
    Point rg;
    double b;
    if (!pair(s, &rg) || !coordinate(s, &b) || rg.x < 0 || rg.x > 1 || rg.y < 0 || rg.y > 1 || b < 0 || b > 1)
        return false;
    *color = (Color){rg.x, rg.y, b};
    return kw(s, "rg", 2) || (initialized && (kw(s, "sc", 2) || kw(s, "scn", 3)));
}

typedef struct {
    Bytes raw;
    Matrix text;
    double size;
    bool relative;
} LabelHead;

static inline bool label_head(Lexer *s, Label *l, Obj font, LabelHead *prior)
{
    const Byte *from = s->p;
    if (prior && prior->raw.len && prior->raw.len < (size_t)(s->end - from) &&
        !memcmp(from, prior->raw.data, prior->raw.len)) {
        // BT, Tf and the linear part of Tm often repeat verbatim. The
        // cached span includes the separator before the translation.
        Lexer next = {from + prior->raw.len, s->end};
        Point v;
        if (pair(&next, &v) && kw(&next, prior->relative ? "Td" : "Tm", 2)) {
            l->name = font;
            l->size = prior->size;
            l->text = prior->text;
            l->text.e = v.x;
            l->text.f = v.y;
            *s = next;
            return true;
        }
    }
    if (!kw(s, "BT", 2)) return false;
    spaces(s);
    if (font.kind) {
        if (s->end - s->p <= (ptrdiff_t)font.raw.len || memcmp(s->p, font.raw.data, font.raw.len) ||
            !delim(s->p[font.raw.len]))
            return false;
        s->p += font.raw.len;
        l->name = font;
    } else {
        l->name = token(s);
        if (l->name.kind != NAME) return false;
    }
    if (!coordinate(s, &l->size) || !kw(s, "Tf", 2)) return false;
    Point a, b, c;
    spaces(s);
    const Byte *position = s->p;
    if (!pair(s, &a)) return false;
    bool relative = kw(s, "Td", 2);
    if (relative) l->text = (Matrix){1, 0, 0, 1, a.x, a.y};
    else {
        if (!pair(s, &b)) return false;
        spaces(s);
        position = s->p;
        if (!pair(s, &c) || !kw(s, "Tm", 2)) return false;
        l->text = (Matrix){a.x, a.y, b.x, b.y, c.x, c.y};
    }
    if (prior && position > from && white(position[-1]))
        *prior = (LabelHead){{from, (size_t)(position - from)}, l->text, l->size, relative};
    return true;
}

// Alternate strings and zero-offset TJ arrays share exactly the
// advances of a literal Tj. Decode into a bounded scratch span. It is
// used solely for this label and never becomes part of a template.
static bool text_bytes(Lexer *s, Label *l, bool array, Byte *scratch)
{
    Byte buffer[1024];
    Byte *out = scratch ? scratch : buffer;
    size_t n = 0;
    for (unsigned j = 0;; ++j) {
        if (j >= 256) return false;
        spaces(s);
        if (array && s->p < s->end && *s->p == ']') {
            ++s->p;
            break;
        }
        Obj str = token(s);
        if (array && str.kind == NUMBER && !str.num) continue;
        Buffer decoded = {out + n, 0, sizeof buffer - n};
        if (str.kind != STRING || str.raw.len > decoded.cap || !unquote(str, &decoded, decoded.cap) ||
            decoded.len > 256 - n)
            return false;
        for (size_t i = 0; i < decoded.len; ++i)
            if (out[n + i] < 32 || out[n + i] > 126) return false;
        n += decoded.len;
        if (!array) break;
    }
    l->string = (Bytes){scratch, scratch ? n : 0};
    return kw(s, array ? "TJ" : "Tj", 2) && kw(s, "ET", 2);
}

static inline bool label(Lexer *s, Label *l, Obj font, LabelHead *prior, Byte *scratch)
{
    if (!label_head(s, l, font, prior)) return false;
    spaces(s);
    bool array = s->p < s->end && *s->p == '[';
    if (array) {
        ++s->p;
        spaces(s);
    }
    const Byte *p = s->p;
    if (p == s->end || *p++ != '(') return text_bytes(s, l, array, scratch);
    const Byte *start = p;
    while (p < s->end && *p != ')') {
        Byte ch = *p++;
        if (ch < 32 || ch > 126 || ch == '(' || ch == '\\') return text_bytes(s, l, array, scratch);
    }
    if (p == s->end || p - start > 256) return false;
    Lexer q = {p + 1, s->end};
    if (array) {
        spaces(&q);
        if (q.p == q.end || *q.p++ != ']') return text_bytes(s, l, array, scratch);
    }
    if (!kw(&q, array ? "TJ" : "Tj", 2) || !kw(&q, "ET", 2)) return false;
    l->string = (Bytes){start, (size_t)(p - start)};
    *s = q;
    return true;
}

static inline bool record(Lexer *s, const Batch *batch, Record *r, bool initialized)
{
    switch (batch->kind) {
    case OUTLINES: return subpath(s, &r->shape, true);
    case POLYGONS:
        return rgb(s, &r->color, initialized) && subpath(s, &r->shape, false) &&
               (kw(s, "f", 1) || kw(s, "F", 1) || kw(s, "f*", 2));
    case LABELS: return label(s, &r->label, batch->font, NULL, NULL);
    }
    return false;
}

// A single path can span several stream fragments. S in a comment
// does not terminate it. Ordinary operands in a batch stroke can only
// be numbers. Validation of the full intervening path is still required.
static const Byte *stroke_end(const Byte *start, const Byte *end)
{
    for (const Byte *p = start; p < end;) {
        const Byte *q = memchr(p, 'S', (size_t)(end - p));
        if (!q) break;
        const Byte *line = q;
        while (line > p && line[-1] != '%' && line[-1] != '\r' && line[-1] != '\n') --line;
        if (line == p || line[-1] != '%') return q;
        p = q + 1;
        while (p < end && *p != '\r' && *p != '\n') ++p;
    }
    return NULL;
}

// A proposed split must leave a complete token. In particular f*
// must not turn into f at the edge of a worker's range. Both halves
// are parsed independently, including comments and strings.
static const Byte *boundary(const Byte *p, const Byte *end, BatchKind kind)
{
    const Byte *limit = end - p > 4096 ? p + 4096 : end;
    for (; p < limit; ++p) {
        const Byte *next;
        if (kind == POLYGONS && (*p == 'f' || *p == 'F')) {
            next = p + 1;
            if (*p == 'f' && next < end && *next == '*') ++next;
        } else if (kind == OUTLINES && *p == 'h') next = p + 1;
        else if (kind == OUTLINES && *p == 'r' && end - p >= 2 && p[1] == 'e') next = p + 2;
        else if (kind == LABELS && *p == 'E' && end - p >= 2 && p[1] == 'T') next = p + 2;
        else continue;
        // Calls always start strictly inside the input range.
        if (delim(p[-1]) && (next == end || delim(*next))) return next;
    }
    return NULL;
}

static inline double em(Matrix m, Label label)
{
    Matrix c = concat(m, label.text);
    return fabs(label.size) * fmax(fabs(c.a) + fabs(c.b), fabs(c.c) + fabs(c.d));
}

// Uniform scale can be carried by either Tf or Tm. Extract it only
// for outline lookup, preserving the original text spacing and rise.
static inline double normalize_text(Matrix *m)
{
    if (m->a == m->d && m->b == 0 && m->c == 0 && m->a > 0) {
        double scale = m->a;
        m->a = m->d = 1;
        m->b = m->c = 0;
        return scale;
    }
    return 1;
}

static inline bool same_text(Matrix a, Matrix b)
{
    normalize_text(&b);
    return a.a == b.a && a.b == b.b && a.c == b.c && a.d == b.d;
}

static bool simple(const Polygon *poly, Point center);

// A join must intersect at most two rows and two columns. The
// transformed square bounds bevel, round and miter joins. Use the
// square root of the Jacobian to express both lengths and width:
// their product is the exact area scale even for a sheared pen.
static inline double pen_norm(Matrix m) { return fmax(fabs(m.a) + fabs(m.c), fabs(m.b) + fabs(m.d)); }

static bool thin_pen(Matrix m, Pen pen)
{
    double norm = pen_norm(m);
    return (!pen.dash || (stroke_outline && pen.dash->period > 1e-8)) && pen.width > 0 && pen.width * norm < .95 &&
           fabs(determinant(m)) > norm * norm * 1e-8;
}

bool batch_probe(Batch *batch, Lexer *input, Matrix m, Pen pen, bool initialized, bool final, bool continuing,
                 bool exhaustive, bool first)
{
    Lexer s = *input;
    spaces(&s);
    // A page that shows one form and nothing else.
    if (first && !continuing && !exhaustive && final && s.p < s.end && s.end - s.p <= 4096 &&
        (*s.p == 'q' || *s.p == '/') && interpret && scene_free && place && paint_over) {
        Matrix outer;
        Obj key = invocation(s, &outer);
        if (key.kind) {
            *batch = (Batch){.kind = FORM_RUN, .font = key, .text = outer, .code = {s.p, (size_t)(s.end - s.p)}};
            input->p = s.end;
            return true;
        }
    }
    if (!continuing && s.p < s.end && *s.p == 'q') { return compound_probe(batch, input, m, pen); }
    // A tile set and its job tickets cost more than dispatching a
    // few hundred ordinary operators. Retain short continuations.
    if (!continuing && s.end - s.p < 16384) return false;
    const Byte *start = s.p;
    Record r;
    *batch = (Batch){0};
    if (continuing) {
        const Byte *end = stroke_end(s.p, s.end);
        if ((!end && final) || (end && end != s.p && !delim(end[-1])) || (end && end + 1 < s.end && !delim(end[1])))
            return false;
        batch->open = !end;
        batch->kind = OUTLINES;
        batch->code = (Bytes){start, (size_t)((end ? end : s.end) - start)};
        input->p = end ? end + 1 : s.end;
        return true;
    }
    if (*start == 'B') {
        if (!label(&s, &r.label, (Obj){0}, NULL, NULL) || r.label.size < 0 || em(m, r.label) > 2.5) return false;
        batch->kind = LABELS;
        batch->font = r.label.name;
        batch->text = r.label.text;
        normalize_text(&batch->text);
    } else {
        if (*start != '/' && *start != '+' && *start != '.' && *start != '-' && !digit(*start)) return false;
        batch->kind = POLYGONS;
        if (!record(&s, batch, &r, initialized)) {
            s.p = start;
            if (!thin_pen(m, pen)) return false;
            bool extra = false;
            for (int n = 0; n < 2;) {
                Lexer at = s;
                if (subpath(&s, &r.shape, true)) {
                    ++n;
                    continue;
                }
                s = at;
                if (extra || pen.dash || !paint_over || !other_contour(&s, NULL)) return false;
                extra = true;
            }
            if (pen.dash) {
                for (int i = 1; i < r.shape.n; ++i) {
                    double x = r.shape.p[i].x - r.shape.p[0].x;
                    double y = r.shape.p[i].y - r.shape.p[0].y;
                    if (fabs(x) + fabs(y) > 24 * pen.dash->period || fabs(m.a * x + m.c * y) > 4 ||
                        fabs(m.b * x + m.d * y) > 4)
                        return false;
                }
            }
            const Byte *end = stroke_end(s.p, s.end);
            if (!end && final) return false;
            if (end && (end - start < 16384 || !delim(end[-1]) || (end + 1 != s.end && !delim(end[1])))) return false;
            batch->open = !end;
            if (!end) end = s.end;
            batch->kind = OUTLINES;
            batch->code = (Bytes){start, (size_t)(end - start)};
            input->p = batch->open ? end : end + 1;
            return true;
        }
        // Start a packed fill run with a small primitive. Wide bands
        // belong in the rectangle stack, where their shared extent is
        // integrated once. A subsequent outlier inside a packed run is
        // still supported by the bounded column splitter.
        Point a = r.shape.p[0];
        if (s.p[-1] == '*' && !simple(&r.shape, a)) return false;
        for (int j = 1; j < r.shape.n; ++j) {
            double dx = r.shape.p[j].x - a.x, dy = r.shape.p[j].y - a.y;
            if (fabs(m.a * dx + m.c * dy) > CELL_SIDE - 1 || fabs(m.b * dx + m.d * dy) > CELL_SIDE - 1) return false;
        }
    }
    // Most records on a page are not one of many of their kind. See that first,
    // before looking for others far away.
    while (s.p - start < 2048)
        if (!record(&s, batch, &r, true) ||
            (batch->kind == LABELS && (em(m, r.label) > 2.5 || !same_text(batch->text, r.label.text))))
            return false;
    // Jump over the middle of long runs. Only the final complete record
    // matters to the interpreter's graphics state. The paint pass verifies
    // the skipped records and applies them in their original order.
#ifdef EMIPDF_NO_LAYOUT
    exhaustive = true;
#endif
    // A failed job is retried in exhaustive mode. Then the first
    // foreign operator remains in the lexer for the main interpreter.
    for (ptrdiff_t step = 65536; !exhaustive && s.end - s.p > 4096;) {
        // Narrow the final jump near a transition. A long tail of
        // otherwise regular records need not run twice on the owner.
        if (step > s.end - s.p - 1024) step = s.end - s.p - 1024;
        Lexer guess = {boundary(s.p + step, s.end, batch->kind), s.end};
        Record check;
        if (!guess.p || !record(&guess, batch, &check, true)) {
            if (step <= 4096) break;
            step /= 2;
            continue;
        }
        if (batch->kind == LABELS) r.label = check.label;
        else r.color = check.color;
        s = guess;
    }
    for (;;) {
        if (batch->kind == LABELS) batch->final_size = r.label.size;
        else batch->final_color = r.color;
        Lexer more = s;
        if (!record(&more, batch, &r, true) ||
            (batch->kind == LABELS && (em(m, r.label) > 2.5 || !same_text(batch->text, r.label.text))))
            break;
        s = more;
    }
    batch->code = (Bytes){start, (size_t)(s.p - start)};
    *input = s;
    return true;
}

// Thin outline fragments can share an additive buffer only when their
// ink sets are disjoint. Certify the commonly encountered row-major
// arrangement in path coordinates. Each row may run in either direction.
// The first and last rows are retained so independent workers can join
// their proofs at packet boundaries.
typedef struct {
    Box first, last;
    double gap;
    int direction;
    bool any;
} Rows;

static inline bool extend(Rows *rows, Box b)
{
    if (!rows->any) {
        rows->any = true;
        rows->first = rows->last = b;
        rows->gap = INFINITY;
        return true;
    }
    Box a = rows->last;
    if (b.y0 == a.y0 && b.y1 == a.y1) {
        double gap;
        if (b.x0 >= a.x1) {
            gap = b.x0 - a.x1;
            rows->last.x1 = b.x1;
        } else if (b.x1 <= a.x0) {
            gap = a.x0 - b.x1;
            rows->last.x0 = b.x0;
        } else return false;
        if (gap < rows->gap) rows->gap = gap;
        if (!rows->direction) rows->first = rows->last;
        return true;
    }
    int direction = b.y0 >= a.y1 ? 1 : b.y1 <= a.y0 ? -1 : 0;
    if (!direction || (rows->direction && direction != rows->direction)) return false;
    double gap = direction > 0 ? b.y0 - a.y1 : a.y0 - b.y1;
    if (gap < rows->gap) rows->gap = gap;
    rows->direction = direction;
    rows->last = b;
    return true;
}

// Four consistently turning, axis-parallel sides. Collinear vertices
// may split a side but a reversal or an extra turn invalidates the proof.
static inline bool certify(Rows *rows, const Polygon *poly, double radius, Box *box)
{
    if (poly->n == 4) {
        const Point *v = poly->p;
        if ((v[0].x == v[1].x && v[1].y == v[2].y && v[2].x == v[3].x && v[3].y == v[0].y) ||
            (v[0].y == v[1].y && v[1].x == v[2].x && v[2].y == v[3].y && v[3].x == v[0].x)) {
            Point a = v[0], b = v[2];
            if (!(fabs(b.x - a.x) > 2 * radius && fabs(b.y - a.y) > 2 * radius)) return false;
            *box = (Box){a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y};
            return extend(rows, (Box){box->x0 - radius, box->y0 - radius, box->x1 + radius, box->y1 + radius});
        }
        return false;
    }
    Point a = poly->p[poly->n - 1];
    Box b = {a.x, a.y, a.x, a.y};
    int first = -1, prev = -1, turns = 0, turn = 0;
    for (int i = 0; i < poly->n; ++i) {
        Point q = poly->p[i];
        if (q.x != a.x && q.y != a.y) return false;
        if (equal(a, q)) continue;
        int side = q.x > a.x ? 0 : q.y > a.y ? 1 : q.x < a.x ? 2 : 3;
        if (first < 0) first = side;
        else if (prev != side) {
            int k = (side - prev + 4) & 3;
            if (k == 2 || (turn && k != turn)) return false;
            turn = k;
            ++turns;
        }
        prev = side;
        if (q.x < b.x0) b.x0 = q.x;
        if (q.x > b.x1) b.x1 = q.x;
        if (q.y < b.y0) b.y0 = q.y;
        if (q.y > b.y1) b.y1 = q.y;
        a = q;
    }
    if (turns + (first != prev) != 4 || (first != prev && ((first - prev + 4) & 3) != turn) ||
        !(b.x1 - b.x0 > 2 * radius && b.y1 - b.y0 > 2 * radius))
        return false;
    *box = b;
    return extend(rows, (Box){b.x0 - radius, b.y0 - radius, b.x1 + radius, b.y1 + radius});
}

// A worker paints a contiguous part of the stream into its own sparse
// tiles. Combining these tiles in order handles overlapping colored fills
// without per-primitive synchronization.
typedef struct {
    float r, g, b, a;
} Cell;

// Marks that come in no order touch many tiles, and each of them seldom. A piece
// that begins like that only notes from then on what it touches, pixel after
// pixel. In its turn that goes straight into the tiles of the pieces before it.
// If the notes take more than half the room of all tiles, it goes back to these.
enum { NOTES = 4000, SCATTERED = 128, NEW_COLOR = 0xffffffffu };
typedef struct {
    uint32_t at;
    float a;
} Note;  // a colour takes two: {NEW_COLOR,r}, {g,b}
typedef struct Notes {
    struct Notes *next;
    int n;
    Note note[NOTES];
} Notes;
typedef struct {
    Lexer range;
    Chunk *chunk;
    const Byte *stop, *last, *failed;
    Arena arena;
    void **tiles;
    int nx, w, h;
    Matrix m;
    double width, radius, scale, margin, trim;
    Point slope[2];
    bool parallel;
    bool round, recover, unordered;
    size_t stroke_cells;
    const Pen *dashed;
    struct DashContour *contours;
    unsigned compiled;
    Rows rows;
    const Micro *glyphs;
    const Batch *batch;
    size_t records, large_cells;
    bool noting;
    Arena diary;
    Notes *first, *last_notes;
    unsigned pages, touched;
    Color noted;
} Piece;
typedef struct {
    Piece *pieces;
    int n;
    Frame *im;
    Color ink;
    Piece **sources;
    Box window;
    bool clipped;
    Byte *mask;
    const float *linear;
    float gain;
} Pass;

static inline void add_ink(float *at, double area) { *at += area > 1 ? 1 : (float)area; }

static inline void add_color(Cell *dst, double area, const Color *color)
{
    float a = area > 1 ? 1 : (float)area;
    float inv = 1 - a;
    dst->r = (float)color->r * a + dst->r * inv;
    dst->g = (float)color->g * a + dst->g * inv;
    dst->b = (float)color->b * a + dst->b * inv;
    dst->a = a + dst->a * inv;
}

static inline void *tile_at(Piece *p, int t, bool colors)
{
    void *tile = p->tiles[t];
    if (!tile) {
        size_t bytes = TILE * TILE * (colors ? sizeof(Cell) : sizeof(float));
        tile = take(&p->arena, bytes, 1);
        if (!tile) return NULL;
        memset(tile, 0, bytes);
        p->tiles[t] = tile;
    }
    return tile;
}

static __attribute__((noinline)) void *new_tile(Piece *p, int t, bool colors)
{
    if (p->chunk && ++p->touched == SCATTERED && p->records < 32 * SCATTERED) p->noting = true;
    return tile_at(p, t, colors);
}

static inline void *get_tile(Piece *p, int x, int y, const Color *color)
{
    int t = (y / TILE) * p->nx + x / TILE;
    return p->tiles[t] ? p->tiles[t] : new_tile(p, t, color != NULL);
}

static bool paint_notes(Piece *to, const Piece *from)
{
    bool colors = from->batch->kind == POLYGONS;
    size_t cell = colors ? sizeof(Cell) : sizeof(float);
    Color color = {0};
    for (const Notes *b = from->first; b; b = b->next)
        for (int i = 0; i < b->n; ++i) {
            Note q = b->note[i];
            if (q.at == NEW_COLOR) {
                float g;
                memcpy(&g, &b->note[++i].at, sizeof g);
                color = (Color){q.a, g, b->note[i].a};
                continue;
            }
            // The pixels are anywhere on the page.
            if (i + 24 < b->n) {
                uint32_t next = b->note[i + 24].at;
                const Byte *tile = next / (TILE * TILE) < (unsigned)from->nx * ((from->h + TILE - 1) / TILE)
                                       ? to->tiles[next / (TILE * TILE)]
                                       : NULL;
                if (tile) __builtin_prefetch(tile + next % (TILE * TILE) * cell, 1);
            }
            void *tile = tile_at(to, (int)(q.at / (TILE * TILE)), colors);
            if (!tile) return false;
            unsigned at = q.at % (TILE * TILE);
            if (colors) add_color((Cell *)tile + at, q.a, &color);
            else add_ink((float *)tile + at, q.a);
        }
    return true;
}

static void forget(Piece *p)
{
    reset(&p->diary);
    p->first = p->last_notes = NULL;
    p->pages = 0;
}

static bool spread(Piece *p)
{
    if (!p->noting) return true;
    p->noting = false;
    bool ok = paint_notes(p, p);
    forget(p);
    return ok;
}

// Room for some notes, or NULL. Then the piece has gone over to tiles, or
// there is no memory and it still takes notes.
static __attribute__((noinline)) Note *next_page(Piece *p)
{
    size_t cell = p->batch->kind == POLYGONS ? sizeof(Cell) : sizeof(float);
    if ((p->pages + 1) * sizeof(Notes) > (size_t)p->nx * ((p->h + TILE - 1) / TILE) * TILE * TILE * cell / 2) {
        if (!spread(p)) p->noting = true;
        return NULL;
    }
    Notes *b = take(&p->diary, 1, sizeof *b);
    if (!b) return NULL;
    b->next = NULL;
    b->n = 0;
    if (p->last_notes) p->last_notes->next = b;
    else p->first = b;
    p->last_notes = b;
    ++p->pages;
    p->noted = (Color){-1, -1, -1};
    return b->note;
}

static inline Note *note_room(Piece *p, const Color *color, int need)
{
    Notes *b = p->last_notes;
    Note *q = b && b->n + need + 2 <= (int)NOTES ? b->note + b->n : next_page(p);
    if (!q) return NULL;
    if (color && (color->r != p->noted.r || color->g != p->noted.g || color->b != p->noted.b)) {
        float g = (float)color->g;
        p->noted = *color;
        q[0] = (Note){NEW_COLOR, (float)color->r};
        memcpy(&q[1].at, &g, sizeof g);
        q[1].a = (float)color->b;
        p->last_notes->n += 2;
        q += 2;
    }
    return q;
}

static inline uint32_t place_of(const Piece *p, int x, int y)
{ return (uint32_t)((y / TILE) * p->nx + x / TILE) * (TILE * TILE) + (uint32_t)((y % TILE) * TILE + x % TILE); }

static inline bool put(Piece *p, int x, int y, double a, const Color *color)
{
    if ((unsigned)x >= (unsigned)p->w || (unsigned)y >= (unsigned)p->h || (color ? !(a > 0) : a == 0)) return true;
    if (p->noting) {
        Note *q = note_room(p, color, 1);
        if (q) {
            *q = (Note){place_of(p, x, y), (float)a};
            ++p->last_notes->n;
            return true;
        }
        if (p->noting) return false;
    }
    void *tile = get_tile(p, x, y, color);
    if (!tile) return false;
    int at = (y % TILE) * TILE + x % TILE;
    if (color) add_color((Cell *)tile + at, a, color);
    else add_ink((float *)tile + at, a);
    return true;
}

// Four adjacent cells usually have the same sparse tile. Resolve
// the common address just once when the full block is in bounds.
static inline bool put_square(Piece *p, int x, int y, const Color *color, double a, double b, double c, double d)
{
    if ((unsigned)x >= (unsigned)(p->w - 1) || (unsigned)y >= (unsigned)(p->h - 1) || x % TILE == TILE - 1 ||
        y % TILE == TILE - 1)
        return put(p, x, y, a, color) && put(p, x + 1, y, b, color) && put(p, x, y + 1, c, color) &&
               put(p, x + 1, y + 1, d, color);
    if (p->noting) {
        Note *q = note_room(p, color, 4);
        if (q) {
            uint32_t at = place_of(p, x, y);
            q[0] = (Note){at, (float)a};
            q[1] = (Note){at + 1, (float)b};
            q[2] = (Note){at + TILE, (float)c};
            q[3] = (Note){at + TILE + 1, (float)d};
            p->last_notes->n += 4;
            return true;
        }
        if (p->noting) return false;
    }
    void *tile = get_tile(p, x, y, color);
    if (!tile) return false;
    int at = (y % TILE) * TILE + x % TILE;
    if (color) {
        Cell *row = (Cell *)tile + at;
        add_color(row, a, color);
        add_color(row + 1, b, color);
        add_color(row + TILE, c, color);
        add_color(row + TILE + 1, d, color);
    } else {
        float *row = (float *)tile + at;
        add_ink(row, a);
        add_ink(row + 1, b);
        add_ink(row + TILE, c);
        add_ink(row + TILE + 1, d);
    }
    return true;
}

// The shared program reader handles 8-bit prediction. Image runs can
// instead reverse the complete filter chain here, keeping the bit depth
// and predictor parameters of *each stage* separate from the final image.
static bool parameter(File *file, Obj d, const char *key, size_t fallback, size_t max, size_t *v)
{
    Obj o = get(file, d, key);
    if (!o.kind || word(o, "null")) {
        *v = fallback;
        return true;
    }
    return natural(o, max, v);
}

static bool reconstruct(File *file, Obj d, Buffer *b)
{
    size_t pred, colors, cols, depth;
    if (!parameter(file, d, "Predictor", 1, 15, &pred)) return false;
    if (pred == 1) return true;
    if (!parameter(file, d, "Colors", 1, 32, &colors) || !colors ||
        !parameter(file, d, "Columns", 1, 1u << 28, &cols) || !cols ||
        !parameter(file, d, "BitsPerComponent", 8, 16, &depth) || !depth || (depth & (depth - 1)))
        return false;
    if (pred == 2) return tiff_rows(b, cols, colors, (unsigned)depth);
    size_t stride = (colors * depth + 7) / 8, row = (cols * colors * depth + 7) / 8;
    if (pred < 10 || b->len % (row + 1)) return false;
    size_t off = 0;
    for (size_t i = 0; i < b->len; i += row + 1) {
        int kind = b->data[i];
        Byte *p = b->data + off;
        memmove(p, b->data + i + 1, row);
        if (!predict_row(p, i ? p - row : NULL, row, (int)stride, kind)) return false;
        off += row;
    }
    b->len = off;
    return true;
}

static bool image_filter(File *file, Obj type, Obj args, Bytes in, Buffer *out, size_t limit)
{
    if (word(args, "null")) args = (Obj){0};
    if (args.kind && args.kind != DICT) return false;
    if (name(type, "FlateDecode") || name(type, "Fl"))
        return flate(in, out, limit, file_pool(file)) && reconstruct(file, args, out);
    if (name(type, "LZWDecode") || name(type, "LZW")) {
        size_t early;
        return parameter(file, args, "EarlyChange", 1, 1, &early) && filter_decode(LZW_FILTER, in, out, limit, early) &&
               reconstruct(file, args, out);
    }
    Encoding e;
    if (name(type, "ASCII85Decode") || name(type, "A85")) e = A85_FILTER;
    else if (name(type, "ASCIIHexDecode") || name(type, "AHx")) e = HEX_FILTER;
    else if (name(type, "RunLengthDecode") || name(type, "RL")) e = RUN_FILTER;
    else return false;
    return filter_decode(e, in, out, limit, false);
}

static bool image_bytes(File *file, Obj d, Buffer *out, size_t need)
{
    Bytes raw;
    if (!stream_payload(file, d, &raw) || raw.len > (256u << 20)) return false;
    Obj filter = get(file, d, "Filter"), args = get(file, d, "DecodeParms");
    if (word(args, "null")) args = (Obj){0};
    if (!filter.kind) return raw.len == need && append(out, raw.data, raw.len, need);
    Lexer types = elements(filter), parms = elements(args);
    Obj next = filter.kind == ARRAY ? object(&types) : filter;
    for (int i = 0; i < 8 && next.kind; ++i) {
        Obj type = resolve(file, next);
        next = filter.kind == ARRAY ? object(&types) : (Obj){0};
        Obj param = args.kind == ARRAY ? resolve(file, object(&parms)) : args;
        if ((args.kind == ARRAY && (!param.kind || (!next.kind && token(&parms).kind))) ||
            (args.kind && args.kind != ARRAY && next.kind))
            return false;
        Buffer tmp = {0};
        // An intermediate stream need not shrink. The last prediction
        // stage can add at most one row tag per byte of final output.
        if (!image_filter(file, type, param, raw, &tmp, next.kind ? (128u << 20) : 2 * need)) {
            discard(&tmp);
            return false;
        }
        discard(out);
        *out = tmp;
        if (!next.kind) return out->len == need;
        raw = bytes(out);
    }
    return false;
}

typedef struct {
    int w, h, n;
    unsigned bits, high;
    size_t stride;
    Buffer data;
    double lo[3], step[3];
    Color palette[256];
    bool indexed;
} Raster;

static bool palette(File *file, Raster *r, Obj cs)
{
    Lexer a = elements(cs);
    if (!name(resolve(file, object(&a)), "Indexed")) return false;
    Obj base = resolve(file, object(&a));
    int n = name(base, "DeviceRGB") ? 3 : name(base, "DeviceGray") ? 1 : 0;
    size_t high;
    if (!n || !natural(resolve(file, object(&a)), 255, &high)) return false;
    Obj lut = resolve(file, object(&a));
    if (token(&a).kind) return false;
    Buffer b = {0};
    bool ok = lut.kind == STRING ? unquote(lut, &b, 65536) : decode_stream(file, lut, &b, 65536);
    if (ok && b.len >= (high + 1) * n) {
        for (size_t i = 0; i <= high; ++i) {
            const Byte *q = b.data + i * n;
            r->palette[i] = (Color){q[0] / 255., q[n / 2] / 255., q[n - 1] / 255.};
        }
        r->indexed = true;
        r->n = 1;
        r->high = (unsigned)high;
    }
    discard(&b);
    return r->indexed;
}

static bool load_raster(File *file, Raster *r, Obj d, bool mask)
{
    size_t w, h, depth;
    Obj interp = get(file, d, "Interpolate"), stencil = get(file, d, "ImageMask");
    if (!name(get(file, d, "Subtype"), "Image") || field(d, "OC").kind || field(d, "Alternates").kind ||
        field(d, "Matte").kind || field(d, "Mask").kind || field(d, "SMaskInData").kind || field(d, "Intent").kind ||
        (interp.kind && !word(interp, "false")) || (stencil.kind && !word(stencil, "false")) ||
        !natural(get(file, d, "Width"), 65536, &w) || !w || !natural(get(file, d, "Height"), 65536, &h) || !h ||
        !natural(get(file, d, "BitsPerComponent"), 16, &depth) || !depth || (depth & (depth - 1)))
        return false;
    Obj cs = get(file, d, "ColorSpace");
    if (name(cs, "DeviceGray")) r->n = 1;
    else if (name(cs, "DeviceRGB")) r->n = 3;
    else if (cs.kind != ARRAY || depth > 8 || !palette(file, r, cs)) return false;
    if (mask && (r->n != 1 || r->indexed || field(d, "SMask").kind)) return false;
    r->bits = (unsigned)depth;
    r->w = (int)w;
    r->h = (int)h;
    r->stride = (w * r->n * depth + 7) / 8;
    size_t bytes = r->stride * h;
    if (bytes > (128u << 20)) return false;
    double max = (1u << depth) - 1;
    double decode[6] = {0, r->indexed ? max : 1, 0, 1, 0, 1};
    Obj map = get(file, d, "Decode");
    if (map.kind && !numbers(map, decode, 2 * r->n)) return false;
    for (int c = 0; c < r->n; ++c) {
        double l = decode[2 * c], u = decode[2 * c + 1];
        if (fabs(l) > 1e6 || fabs(u) > 1e6) return false;
        r->lo[c] = l;
        r->step[c] = (u - l) / max;
    }
    return image_bytes(file, d, &r->data, bytes);
}

static inline double sample_value(const Raster *r, const Byte *row, int x, int channel)
{
    unsigned i = (unsigned)(x * r->n + channel), v;
    if (r->bits == 8) v = row[i];
    else if (r->bits == 16) v = (row[2 * i] << 8) + row[2 * i + 1];
    else {
        unsigned bit = i * r->bits;
        v = (row[bit / 8] >> (8 - r->bits - (bit & 7))) & ((1u << r->bits) - 1);
    }
    return r->lo[channel] + v * r->step[channel];
}

static inline double unit_value(double v) { return v < 0 ? 0 : v > 1 ? 1 : v; }

static inline Color source_color(const Raster *r, const Byte *row, int x)
{
    double a = sample_value(r, row, x, 0);
    if (r->indexed) return r->palette[a < 0 ? 0 : a > r->high ? r->high : (unsigned)(a + .5)];
    a = unit_value(a);
    if (r->n == 1) return (Color){a, a, a};
    return (Color){a, unit_value(sample_value(r, row, x, 1)), unit_value(sample_value(r, row, x, 2))};
}

typedef struct {
    double lo, hi;
    int first, last;
} Span;

static Span sample_span(int cell, double origin, double step, int count)
{
    double a = (cell - origin) / step, b = (cell + 1 - origin) / step;
    if (step < 0) {
        double t = a;
        a = b;
        b = t;
    }
    a = fmax(0, fmin(count, a));
    b = fmax(0, fmin(count, b));
    return (Span){a, b, (int)a, (int)ceil(b)};
}

// Integrate piecewise-constant samples over the actual pixel footprint.
// A lower resolution alpha plane whose edges coincide with sample edges
// can be applied before integration without resampling or halo pixels.
static bool rasterize(Piece *p, const Raster *r, const Raster *mask, Matrix m, size_t *budget, MarkStamp *stamp)
{
    bool transpose = m.a == 0;
    int w = transpose ? p->h : p->w, h = transpose ? p->w : p->h;
    double dx = (transpose ? m.b : m.a) / r->w, dy = -(transpose ? m.c : m.d) / r->h;
    double left = transpose ? m.f : m.e, top = (transpose ? m.e : m.f) - dy * r->h;
    if (!(fabs(dx) > 1e-12 && fabs(dy) > 1e-12 && fabs(dx) < 1e8 && fabs(dy) < 1e8)) return false;
    Box b = mapped_box(m, (Box){0, 0, 1, 1});
    if (transpose) b = (Box){b.y0, b.x0, b.y1, b.x1};
    b = intersect(b, (Box){0, 0, w, h});
    if (!nonempty(b)) return true;
    int x0 = (int)b.x0, x1 = (int)ceil(b.x1), y0 = (int)b.y0, y1 = (int)ceil(b.y1);
    size_t work = (size_t)(x1 - x0 + r->w) * (y1 - y0 + r->h);
    if (work > *budget) return false;
    *budget -= work;
    int mx = 1, my = 1;
    if (mask->w) {
        if (r->w % mask->w || r->h % mask->h) return false;
        mx = r->w / mask->w;
        my = r->h / mask->h;
    }
    double weight = fabs(dx * dy);
    for (int y = y0; y < y1; ++y) {
        Span sy = sample_span(y, top, dy, r->h);
        for (int x = x0; x < x1; ++x) {
            Span sx = sample_span(x, left, dx, r->w);
            double a = 0, red = 0, green = 0, blue = 0;
            for (int j = sy.first; j < sy.last; ++j) {
                const Byte *row = r->data.data + j * r->stride;
                const Byte *alpha = mask->w ? mask->data.data + (j / my) * mask->stride : NULL;
                double yh = (j + 1 < sy.hi ? j + 1 : sy.hi) - (j > sy.lo ? j : sy.lo);
                for (int i = sx.first; i < sx.last; ++i) {
                    double xw = (i + 1 < sx.hi ? i + 1 : sx.hi) - (i > sx.lo ? i : sx.lo);
                    double k = xw * yh;
                    if (alpha) k *= unit_value(sample_value(mask, alpha, i / mx, 0));
                    Color v = source_color(r, row, i);
                    a += k;
                    red += k * v.r;
                    green += k * v.g;
                    blue += k * v.b;
                }
            }
            if (a > 0) {
                Color color = {red / a, green / a, blue / a};
                mark_record(stamp, transpose ? y : x, transpose ? x : y, a * weight, color);
                if (!put(p, transpose ? y : x, transpose ? x : y, a * weight, &color)) return false;
            }
        }
    }
    return true;
}

static bool image_run(Piece *p, Scene *s)
{
    File *file = s->file;
    Lexer cursor = p->range;
    size_t budget = (size_t)256 << 20;
    MarkStamp stamp = {0};
    while (cursor.p < cursor.end) {
        Obj key;
        Matrix m;
        if (p->batch->font.kind == NAME) {
            key = p->batch->font;
            m = concat(p->m, p->batch->text);
            if (!axial(m) || !matrix_ok(m)) return false;
            cursor.p = cursor.end;
        } else if (!image_record(&cursor, p->m, &key, &m)) return false;
        m = picture_place(m, (Box){0, 0, p->w, p->h}, NULL);
        Obj d = resource(file, s->page.resources, "XObject", key);
        if (d.kind != DICT) return false;
        Obj alpha = get(file, d, "SMask");
        size_t before = budget;
        bool more = alpha.kind == DICT && cursor.p < cursor.end;
        if (mark_stamp(&stamp, &p->arena, d.raw, m, p->w, p->h, more, &budget)) {
            for (int j = 0; j < stamp.h; ++j)
                for (int i = 0; i < stamp.w; ++i) {
                    MarkSample v = stamp.samples[j * stamp.w + i];
                    if (v.a && !put(p, stamp.x + i, stamp.y + j, v.a, &(Color){v.r, v.g, v.b})) return false;
                }
            ++p->records;
            continue;
        }
        Raster r = {0}, mask = {0};
        bool valid = load_raster(file, &r, d, false) &&
                     (!alpha.kind || name(alpha, "None") || load_raster(file, &mask, alpha, true)) &&
                     rasterize(p, &r, &mask, m, &budget, &stamp);
        if (stamp.filling) stamp.work = before - budget;
        discard(&r.data);
        discard(&mask.data);
        if (!valid) return false;
        ++p->records;
    }
    return true;
}

// Bound the working set by the control hull padded for the pen and
// miters. Resolve both coverages on a common finer surface before
// reducing, to keep the shared edge of the two marks in registration.
static bool compound_ink(Piece *p, Scene *scene, Combined *g)
{
    Box b = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (int j = 0; j < g->path.n; ++j) {
        Point v = g->path.v[j].p;
        v = map(g->m, v.x, v.y);
        if (!(fabs(v.x) < 1e7 && fabs(v.y) < 1e7)) return false;
        b.x0 = fmin(b.x0, v.x);
        b.y0 = fmin(b.y0, v.y);
        b.x1 = fmax(b.x1, v.x);
        b.y1 = fmax(b.y1, v.y);
    }
    double norm = fmax(fabs(g->m.a) + fabs(g->m.c), fabs(g->m.b) + fabs(g->m.d));
    g->pen.width = visible_width(g->pen.width, longest(g->m));
    double r = 1;
    if (g->paint & 2) {
        r += g->pen.width * .5 * norm * fmax(2, g->pen.join ? 1 : g->pen.miter);
        if (!(r < 1e5 && g->pen.width > 0)) return false;
    }
    b = intersect((Box){b.x0 - r, b.y0 - r, b.x1 + r, b.y1 + r}, (Box){0, 0, p->w, p->h});
    if (!nonempty(b)) return true;
    int x0 = (int)b.x0, y0 = (int)b.y0, x1 = (int)ceil(b.x1), y1 = (int)ceil(b.y1);
    size_t cells = (size_t)(x1 - x0) * (y1 - y0);
    if (cells > 1u << 20) return false;
    int scale = cells < (1u << 17) ? 5 : 3;
    int w = (x1 - x0) * scale, h = (y1 - y0) * scale;
    size_t len = (size_t)w * h * 3;
    Byte *data = mem_new(2, len);
    if (!data) return false;
    Matrix m = concat((Matrix){scale, 0, 0, scale, -scale * x0, -scale * y0}, g->m);
    Draw d = {.kind = FILL, .ink = {.alpha = 1}, .path = view_path(&g->path), .even = g->even, .pen = g->pen};
    Placed layer = {&d, m, IDENTITY, {0, 0, w, h}};
    Frame f = {.w = w, .h = h, .data = data};
    Pool *pool = file_pool(scene->file);
    bool ok = true;
    if (g->paint & 1) ok = paint_over(pool, &f, &layer, 1, true, NULL);
    else memset(f.data, 255, len);
    d.kind = STROKE;
    d.even = false;
    f.data += len;
    if (ok && (g->paint & 2)) ok = paint_over(pool, &f, &layer, 1, true, NULL);
    else memset(f.data, 255, len);
    for (int j = 0; ok && j < y1 - y0; ++j)
        for (int i = 0; i < x1 - x0; ++i) {
            int fill = 0, stroke = 0;
            for (int v = 0; v < scale; ++v) {
                const Byte *a = data + ((size_t)(j * scale + v) * w + i * scale) * 3;
                for (int u = 0; u < scale; ++u, a += 3) {
                    fill += (255 - a[0]) * a[len];
                    stroke += 255 - a[len];
                }
            }
            double a = fill * g->opacity[0] / 255., z = stroke * g->opacity[1];
            if (a + z == 0) continue;
            Color c = {(a * g->color[0].r + z * g->color[1].r) / (a + z),
                       (a * g->color[0].g + z * g->color[1].g) / (a + z),
                       (a * g->color[0].b + z * g->color[1].b) / (a + z)};
            if (!put(p, i + x0, j + y0, (a + z) / (255 * scale * scale), &c)) {
                ok = false;
                break;
            }
        }
    mem_free(data);
    return ok;
}

static bool compound_stage(Piece *p, Scene *scene, Pen pen)
{
    Lexer s = p->range;
    Combined g = {.m = p->m, .pen = pen, .opacity = {1, 1}};
    bool ok = compound_path(&s, scene, &g) && s.p == s.end && !g.pen.dash && compound_ink(p, scene, &g);
    clear_path(&g.path);
    return ok;
}

static inline double area(const Point *v, int n)
{
    if (n < 3) return 0;
    double sum = 0;
    for (int i = 1; i < n - 1; ++i)
        sum += (v[i].x - v[0].x) * (v[i + 1].y - v[0].y) - (v[i].y - v[0].y) * (v[i + 1].x - v[0].x);
    return .5 * fabs(sum);
}

// Split both sides of a pixel boundary in one walk.
static bool split_polygon(const Polygon *in, Polygon *a, Polygon *b, double edge, bool vertical)
{
    a->n = b->n = 0;
    if (!in->n) return true;
    Point prev = in->p[in->n - 1];
    double before = (vertical ? prev.x : prev.y) - edge;
    for (int i = 0; i < in->n; ++i) {
        Point v = in->p[i];
        double d = (vertical ? v.x : v.y) - edge;
        if (a->n > MAX_SIDES + 2 || b->n > MAX_SIDES + 2) return false;
        if ((before < 0) != (d < 0)) {
            double k = before / (before - d);
            Point hit = {prev.x + k * (v.x - prev.x), prev.y + k * (v.y - prev.y)};
            a->p[a->n++] = b->p[b->n++] = hit;
        }
        if (d < 0) a->p[a->n++] = v;
        else b->p[b->n++] = v;
        prev = v;
        before = d;
    }
    return true;
}

// For a 2 by 2 block, use the common grid vertex as the origin of
// the signed area integral. All edges added by clipping then have
// zero determinant. Along each original edge the integrand is
// constant, so split its contribution at no more than two crossings.
static inline bool quadrants(Piece *p, const Polygon *poly, const Color *color, int x, int y)
{
    double sum[4] = {0};
    double a = poly->p[poly->n - 1].x - (x + 1), b = poly->p[poly->n - 1].y - (y + 1);
    int prev = (a > 0) + 2 * (b > 0);
    for (int i = 0; i < poly->n; ++i) {
        double u = poly->p[i].x - (x + 1), v = poly->p[i].y - (y + 1);
        int next = (u > 0) + 2 * (v > 0);
        double det = a * v - b * u;
        if (next == prev) sum[prev] += det;
        else {
            int change = prev ^ next;
            double tx = (change & 1) ? a / (a - u) : 1;
            double ty = (change & 2) ? b / (b - v) : 1;
            double t = tx < ty ? tx : ty;
            sum[prev] += det * t;
            if (change == 3) {
                double end = tx < ty ? ty : tx;
                sum[prev ^ (tx < ty ? 1 : 2)] += det * (end - t);
                t = end;
            }
            sum[next] += det * (1 - t);
        }
        prev = next;
        a = u;
        b = v;
    }
    return put_square(p, x, y, color, .5 * fabs(sum[0]), .5 * fabs(sum[1]), .5 * fabs(sum[2]), .5 * fabs(sum[3]));
}

// For small shapes spanning more than two columns or rows, peel off
// one column, then one row at a time. Each edge intersection is shared
// by the two neighbours. Bound both the work per paint and vertex count.
static bool columns(Piece *p, const Polygon *poly, const Color *color, int x0, int x1, int y0, int y1)
{
    Polygon col, row, horizontal[2], vertical[2];
    const Polygon *columns_left = poly;
    for (int x = x0; x <= x1 && columns_left->n; ++x) {
        const Polygon *rows_left = columns_left;
        if (x != x1) {
            Polygon *rest = horizontal + ((x - x0) & 1);
            if (!split_polygon(columns_left, &col, rest, x + 1, true)) return false;
            columns_left = rest;
            rows_left = &col;
        }
        int low = y0, high = y1;
        if (y1 - y0 >= 4 && rows_left->n) {
            double a = rows_left->p[0].y, b = a;
            for (int i = 1; i < rows_left->n; ++i) {
                double y = rows_left->p[i].y;
                if (y < a) a = y;
                if (y > b) b = y;
            }
            if (a > low) low = (int)floor(a);
            if (b < high) high = (int)floor(b);
        }
        for (int y = low; y <= high && rows_left->n; ++y) {
            const Polygon *cell = rows_left;
            if (y != high) {
                Polygon *rest = vertical + ((y - y0) & 1);
                if (!split_polygon(rows_left, &row, rest, y + 1, false)) return false;
                rows_left = rest;
                cell = &row;
            }
            if (!put(p, x, y, area(cell->p, cell->n), color)) return false;
        }
    }
    return true;
}

static inline double side(Point a, Point b, Point p) { return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x); }

// A fan that sweeps once around its center with every nondegenerate
// wedge facing the same way cannot self-intersect. For other contours
// explicitly check all nonadjacent pairs before using signed area.
static bool simple(const Polygon *poly, Point center)
{
    Point a = poly->p[poly->n - 1];
    unsigned positive = 0, negative = 0;
    int turns = 0;
    for (int i = 0; i < poly->n; ++i) {
        Point b = poly->p[i];
        double d = side(a, b, center);
        positive += d > 0;
        negative += d < 0;
        turns += (a.y > center.y) != (b.y > center.y);
        a = b;
    }
    if (turns == 2 && (positive == (unsigned)poly->n || negative == (unsigned)poly->n)) return true;
    for (int i = 0; i < poly->n; ++i) {
        a = poly->p[i];
        Point b = poly->p[(i + 1) % poly->n];
        for (int j = i + 2; j < poly->n; ++j) {
            if (!i && j + 1 == poly->n) break;
            Point c = poly->p[j], d = poly->p[(j + 1) % poly->n];
            double s = side(a, b, c), t = side(a, b, d);
            if ((s > 0 && t > 0) || (s < 0 && t < 0)) continue;
            s = side(c, d, a);
            t = side(c, d, b);
            if ((s > 0 && t > 0) || (s < 0 && t < 0)) continue;
            return false;
        }
    }
    return true;
}

static bool folded(Piece *p, const Polygon *poly, const Color *color, int x0, int y0)
{
    double cells[CELL_SIDE][CELL_SIDE];
    if (!cell_coverage(poly->p, poly->n, x0, y0, cells)) return false;
    for (int j = 0; j < CELL_SIDE; ++j)
        for (int i = 0; i < CELL_SIDE; ++i)
            if (cells[j][i] > 0 && !put(p, x0 + i, y0 + j, cells[j][i], color)) return false;
    return true;
}

// Integrate each side of a single pixel boundary directly. In
// coordinates relative to the cut, the artificial edges added by
// clipping have zero line integral. Crossing segments contribute two
// triangles whose heights are the original endpoint coordinates.
static inline bool two_cells(Piece *p, const Polygon *poly, const Color *color, int x, int y, bool vertical)
{
    int n = poly->n;
    Point prev = poly->p[n - 1];
    double left = 0, right = 0;
    double edge = vertical ? x + 1 : y + 1;
    double a = (vertical ? prev.x : prev.y) - edge;
    for (int i = 0; i < n; ++i) {
        Point v = poly->p[i];
        double b = (vertical ? v.x : v.y) - edge;
        double h = vertical ? v.y - prev.y : v.x - prev.x;
        if ((a < 0) != (b < 0)) {
            double s = h / (a - b);
            if (a < 0) {
                left += a * a * s;
                right -= b * b * s;
            } else {
                right += a * a * s;
                left -= b * b * s;
            }
        } else if (a < 0) left += (a + b) * h;
        else right += (a + b) * h;
        prev = v;
        a = b;
    }
    return put(p, x, y, .5 * fabs(left), color) && put(p, x + vertical, y + !vertical, .5 * fabs(right), color);
}

static bool polygon(Piece *p, Record *r, bool even)
{
    Polygon *shape = &r->shape;
    double left = INFINITY, right = -INFINITY, top = INFINITY, bottom = -INFINITY;
    for (int i = 0; i < shape->n; ++i) {
        Point q = map(p->m, shape->p[i].x, shape->p[i].y);
        shape->p[i] = q;
        if (q.x < left) left = q.x;
        if (q.x > right) right = q.x;
        if (q.y < top) top = q.y;
        if (q.y > bottom) bottom = q.y;
    }
    if (right <= 0 || bottom <= 0 || left >= p->w || top >= p->h) return true;
    if (!(right - left <= CELL_SIDE - 1 && bottom - top <= CELL_SIDE - 1)) {
        // A single large paint inside a run need not materialize the
        // run as individual Draw objects. Clip simple contours a column
        // at a time. Bound both off-frame traversal and cumulative work.
        if (!(right - left < 65536 && bottom - top < 65536) ||
            !simple(shape, (Point){.5 * (left + right), .5 * (top + bottom)}))
            return false;
        int x0 = (int)floor(left), x1 = (int)floor(right);
        int y0 = (int)floor(top), y1 = (int)floor(bottom);
        size_t cells = (size_t)(x1 - x0 + 1) * (y1 - y0 + 1);
        if (cells > (1u << 24) - p->large_cells) return false;
        p->large_cells += cells;
        return columns(p, shape, &r->color, x0, x1, y0, y1);
    }
    int x0 = (int)floor(left), x1 = (int)floor(right), y0 = (int)floor(top), y1 = (int)floor(bottom);
#ifdef EMIPDF_NO_SIMPLE_POLYGON
    return !even && folded(p, shape, &r->color, x0, y0);
#endif
    if (shape->n > 3 && !simple(shape, (Point){.5 * (left + right), .5 * (top + bottom)}))
        return !even && folded(p, shape, &r->color, x0, y0);
    if (x1 - x0 > 1 || y1 - y0 > 1) return columns(p, shape, &r->color, x0, x1, y0, y1);
    if (x0 == x1 && y0 == y1) return put(p, x0, y0, area(shape->p, shape->n), &r->color);
    if (x0 == x1 || y0 == y1) return two_cells(p, shape, &r->color, x0, y0, x0 != x1);
    return quadrants(p, shape, &r->color, x0, y0);
}

// An edge's contribution to (polygon area minus disk intersection).
// Split at the two circle crossings. The line integral within the disk
// cancels, leaving triangle minus sector on each interval outside.
static double cut_area(const Polygon *part, Point center, double r)
{
    if (part->n < 3) return 0;
    double sum = 0, rr = r * r;
    Point a = part->p[part->n - 1];
    a.x -= center.x;
    a.y -= center.y;
    for (int i = 0; i < part->n; ++i) {
        Point b = {part->p[i].x - center.x, part->p[i].y - center.y};
        double x = b.x - a.x, y = b.y - a.y, len = x * x + y * y, dot = x * a.x + y * a.y;
        double t[4] = {0};
        int n = 1;
        double det = dot * dot - len * (a.x * a.x + a.y * a.y - rr);
        if (len > 0 && det > 0) {
            double l = (-dot - sqrt(det)) / len, h = (-dot + sqrt(det)) / len;
            if (l > 0 && l < 1) t[n++] = l;
            if (h > 0 && h < 1) t[n++] = h;
        }
        t[n++] = 1;
        for (int j = 1; j < n; ++j) {
            double s = .5 * (t[j] + t[j - 1]), u = a.x + s * x, v = a.y + s * y;
            if (u * u + v * v <= rr) continue;
            Point p = {a.x + x * t[j - 1], a.y + y * t[j - 1]}, q = {a.x + x * t[j], a.y + y * t[j]};
            double cross = p.x * q.y - p.y * q.x;
            sum += cross - rr * atan2(cross, p.x * q.x + p.y * q.y);
        }
        a = b;
    }
    return .5 * fabs(sum);
}

// A transformed round join is an ellipse. Pull the clipped sector
// back to the circle with a linear map of absolute determinant one.
static double round_trim(Piece *p, const Polygon *poly, Point center)
{
    Matrix m = p->m;
    if ((m.a == m.d && m.b == -m.c) || (m.a == -m.d && m.b == m.c)) return cut_area(poly, center, .5 * p->width);
    Polygon q;
    q.n = poly->n;
    for (int i = 0; i < q.n; ++i) {
        double x = poly->p[i].x - center.x, y = poly->p[i].y - center.y;
        q.p[i] = (Point){(m.d * x - m.c * y) / p->scale, (m.a * y - m.b * x) / p->scale};
    }
    return cut_area(&q, (Point){0}, .5 * p->width);
}

// Subtract the part of a miter beyond a round or bevel join. This
// square fits at most two rows and columns. Its sides can be oblique.
static bool trim(Piece *p, Point a, Point u, Point v)
{
    double margin = p->margin;
    int x0 = (int)floor(a.x - margin), x1 = (int)floor(a.x + margin);
    int y0 = (int)floor(a.y - margin), y1 = (int)floor(a.y + margin);
    if (x0 == x1 && y0 == y1) return put(p, x0, y0, -p->trim, NULL);
    Polygon q = {.p = {{a.x + u.x, a.y + u.y}, {a.x + u.x + v.x, a.y + u.y + v.y}, {a.x + v.x, a.y + v.y}, a},
                 .n = p->round ? 4 : 3};
    Polygon cols[2], rows[2];
    if (x0 != x1 && !split_polygon(&q, cols, cols + 1, x1, true)) return false;
    for (int x = x0; x <= x1; ++x) {
        const Polygon *c = x0 == x1 ? &q : cols + (x - x0);
        if (y0 != y1 && !split_polygon(c, rows, rows + 1, y1, false)) return false;
        for (int y = y0; y <= y1; ++y) {
            const Polygon *s = y0 == y1 ? c : rows + (y - y0);
            double loss = p->round ? round_trim(p, s, a) : area(s->p, s->n);
            if (!put(p, x, y, -loss, NULL)) return false;
        }
    }
    return true;
}

// The four mitered strips meet at the angle bisectors. Clip these
// convex trapezoids individually, then cut back the outer corners.
static bool full_outline(Piece *p, const Point *v)
{
    Point u = {p->radius * p->m.a, p->radius * p->m.b};
    Point w = {p->radius * p->m.c, p->radius * p->m.d};
    Point a[4], b[4];
    for (int i = 0; i < 4; ++i) {
        double dx = (i == 0 || i == 3) ? -u.x : u.x;
        double dy = (i == 0 || i == 3) ? -u.y : u.y;
        dx += i < 2 ? -w.x : w.x;
        dy += i < 2 ? -w.y : w.y;
        a[i] = (Point){v[i].x + dx, v[i].y + dy};
        b[i] = (Point){v[i].x - dx, v[i].y - dy};
    }
    for (int i = 0; i < 4; ++i) {
        int j = (i + 1) & 3;
        Polygon q = {.n = 4, .p = {a[i], a[j], b[j], b[i]}};
        int x0 = (int)floor(fmin(v[i].x, v[j].x) - p->margin);
        int x1 = (int)floor(fmax(v[i].x, v[j].x) + p->margin);
        int y0 = (int)floor(fmin(v[i].y, v[j].y) - p->margin);
        int y1 = (int)floor(fmax(v[i].y, v[j].y) + p->margin);
        size_t cells = (size_t)(x1 - x0 + 1) * (y1 - y0 + 1);
        if (cells > (1u << 26) - p->stroke_cells) return false;
        p->stroke_cells += cells;
        // The clipped strip has no internal crossings. Use the same
        // area integrals as a fill when it spans at most four pixels.
        bool ok;
        if (x1 - x0 > 1 || y1 - y0 > 1) ok = columns(p, &q, NULL, x0, x1, y0, y1);
        else if (x0 == x1 && y0 == y1) ok = put(p, x0, y0, area(q.p, 4), NULL);
        else if (x0 == x1 || y0 == y1) ok = two_cells(p, &q, NULL, x0, y0, x0 != x1);
        else ok = quadrants(p, &q, NULL, x0, y0);
        if (!ok) return false;
    }
    if (!p->trim) return true;
    Point l = {-u.x, -u.y}, t = {-w.x, -w.y};
    return trim(p, v[0], l, t) && trim(p, v[1], u, t) && trim(p, v[2], u, w) && trim(p, v[3], l, w);
}

#ifndef EMIPDF_NO_STRIP
// Slanted sides can cross many cells. Certify the order by walking
// both sequences of grid intersections. If their order ever changes
// across the strip, at least one adjacent pair on the centre line
// switches. The two lines of that pair meet at a vertex in the strip.
static bool clear_strip(Point a, Point b, int x, int y, int u, int v, double bound)
{
    int sx = u > x ? 1 : -1, sy = v > y ? 1 : -1;
    while (x != u && y != v) {
        double d = side(a, b, (Point){x + (sx > 0), y + (sy > 0)});
        if (fabs(d) <= bound) return false;
        if ((d > 0) == (sx == sy)) x += sx;
        else y += sy;
    }
    return true;
}

static bool long_strip(Piece *p, Point a, Point b, int x, int y, int u, int v, double mass)
{
    double dx = b.x - a.x, dy = b.y - a.y;
    int sx = u > x ? 1 : -1, sy = v > y ? 1 : -1;
    double ix = x == u ? 0 : 1 / fabs(dx), iy = y == v ? 0 : 1 / fabs(dy);
    double tx = x == u ? 2 : (x + (sx > 0) - a.x) / dx;
    double ty = y == v ? 2 : (y + (sy > 0) - a.y) / dy;
    double t = 0, cut = p->trim;
    while (x != u || y != v) {
        double end = tx < ty ? tx : ty;
        if (!put(p, x, y, mass * (end - t) - cut, NULL)) return false;
        cut = 0;
        if (tx < ty) {
            x += sx;
            tx = x == u ? 2 : tx + ix;
        } else {
            y += sy;
            ty = y == v ? 2 : ty + iy;
        }
        t = end;
    }
    return put(p, x, y, mass * (1 - t), NULL);
}

// If both joins lie wholly in their respective pixels, and no grid
// vertex lies within the strip, each pixel cut is affine as we move
// across the strip's width. Its midpoint integral is then exact. The
// extra and missing miter triangles at the ends have equal area.
static inline bool plain_strip(Piece *p, Point a, Point b, int x, int y, int u, int v, double mass)
{
    if (x == u && y == v) return put(p, x, y, mass - p->trim, NULL);
    if (abs(x - u) > 1 || abs(y - v) > 1) return long_strip(p, a, b, x, y, u, v, mass);
    double tx = x == u ? 2 : (x + (u > x) - a.x) / (b.x - a.x);
    double ty = y == v ? 2 : (y + (v > y) - a.y) / (b.y - a.y);
    double t = tx < ty ? tx : ty;
    if (!put(p, x, y, mass * t - p->trim, NULL)) return false;
    if (x != u && y != v) {
        double end = tx < ty ? ty : tx;
        if (!put(p, tx < ty ? u : x, tx < ty ? y : v, mass * (end - t), NULL)) return false;
        t = end;
    }
    return put(p, u, v, mass * (1 - t), NULL);
}
#if defined(VECTOR_DECIMALS)
// Integrate all four segments of a small box together. At most one
// vertical and one horizontal grid line can cut the box. A projection
// onto either axis gives the fraction of a segment inside that half
// plane. Intersect the two fractions as prefixes for equal slopes,
// or as a prefix and suffix for opposite slopes.
typedef double Four __attribute__((vector_size(32)));
typedef long long Mask __attribute__((vector_size(32)));
static inline Four choose(Mask test, Four yes, Four no) { return (Four)((test & (Mask)yes) | (~test & (Mask)no)); }
static inline Four clamp4(Four distance, Four limit)
{
    Four a = choose(distance > 0, distance, (Four){0});
    return choose(a < limit, a, limit);
}
static inline double sum4(Four v) { return (v[0] + v[1]) + (v[2] + v[3]); }
static inline Four floor4(Four v)
{
#if defined(__AVX2__)
    return _mm256_floor_pd(v);
#else
    float64x2_t part[2];
    memcpy(part, &v, sizeof v);
    part[0] = vrndmq_f64(part[0]);
    part[1] = vrndmq_f64(part[1]);
    memcpy(&v, part, sizeof v);
    return v;
#endif
}
static inline Four min4(Four v)
{
    Four w = __builtin_shufflevector(v, v, 2, 3, 0, 1);
    v = choose(v < w, v, w);
    w = __builtin_shufflevector(v, v, 1, 0, 3, 2);
    return choose(v < w, v, w);
}
static inline bool any4(Mask v)
{
#if defined(__AVX2__)
    return _mm256_movemask_pd((Four)v) != 0;
#else
    return (v[0] | v[1] | v[2] | v[3]) != 0;
#endif
}
static inline bool quad(Piece *p, Four x, Four y, Four px, Four py, const double *length)
{
    Four u = px + 1. - x, w = py + 1. - y;
    Four next_x = __builtin_shufflevector(u, u, 1, 2, 3, 0);
    Four next_y = __builtin_shufflevector(w, w, 1, 2, 3, 0);
    Four len = {length[0], length[1], length[0], length[1]};
    Four d = u * next_y - w * next_x, bound = len * (.5 * p->width + 1e-8);
    Mask hit = d * d <= bound * bound;
    if (any4(hit)) {
        Point v[4];
        for (int i = 0; i < 4; ++i) v[i] = (Point){x[i], y[i]};
        return full_outline(p, v);
    }
    Point l = p->slope[0], t = p->slope[1];
    Four mass = len * p->width;
    Four h = clamp4(choose(u > next_x, u, next_x) * (Four){l.x, t.x, l.x, t.x}, mass);
    Four k = clamp4(choose(w > next_y, w, next_y) * (Four){l.y, t.y, l.y, t.y}, mass);
    Four gap = h + k - mass;
    Four opposite = choose(gap > 0, gap, (Four){0});
    Four same = choose(h < k, h, k);
    Mask parity = {-1, 0, -1, 0};
    Four both = p->parallel ? choose(parity, same, opposite) : choose(parity, opposite, same);
    Four trim4 = (Four){1, 1, 1, 1} * p->trim;
    double left = sum4(h - choose(u > 0, trim4, (Four){0}));
    double top = sum4(k - choose(w > 0, trim4, (Four){0}));
    double corner = sum4(both - choose((u > 0) & (w > 0), trim4, (Four){0}));
    double total = sum4(mass - trim4);
    return put_square(p, (int)px[0], (int)py[0], NULL, corner, top - corner, left - corner,
                      total - left - top + corner);
}
#endif
#endif

static bool draw_box(Piece *p, Box box)
{
    Matrix m = p->m;
    Point v[4];
#if defined(VECTOR_DECIMALS) && !defined(EMIPDF_NO_STRIP)
    // Keep corners in separate x and y vectors all the way through
    // integration. Check the actual pixel indices before using a
    // single grid crossing per axis, even at large translations.
    Four sx = {box.x0, box.x1, box.x1, box.x0}, sy = {box.y0, box.y0, box.y1, box.y1};
    Four fx = m.a * sx + m.c * sy + m.e, fy = m.b * sx + m.d * sy + m.f;
    if (any4(~((fx > -1e7) & (fx < 1e7) & (fy > -1e7) & (fy < 1e7)))) return false;
    Four ix = floor4(fx), iy = floor4(fy);
    Four dx = fx - ix - .5, dy = fy - iy - .5;
    double safe = .5 - p->margin;
    bool near = any4((dx >= safe) | (dx <= -safe) | (dy >= safe) | (dy <= -safe));
    double length[2] = {(box.x1 - box.x0) * p->scale, (box.y1 - box.y0) * p->scale};
    if (p->slope[0].x && !near) {
        Four px = min4(ix), py = min4(iy);
        if (!any4((ix > px + 1.) | (iy > py + 1.))) return quad(p, fx, fy, px, py, length);
    }
    int x[4], y[4];
    for (int i = 0; i < 4; ++i) {
        v[i] = (Point){fx[i], fy[i]};
        x[i] = (int)ix[i];
        y[i] = (int)iy[i];
    }
    if (near) return full_outline(p, v);
#else
    v[0] = map(m, box.x0, box.y0);
    v[1] = map(m, box.x1, box.y0);
    v[2] = map(m, box.x1, box.y1);
    v[3] = map(m, box.x0, box.y1);
    for (int i = 0; i < 4; ++i)
        if (!(fabs(v[i].x) < 1e7 && fabs(v[i].y) < 1e7)) return false;
#ifndef EMIPDF_NO_STRIP
    int x[4], y[4];
    for (int i = 0; i < 4; ++i) {
        x[i] = (int)floor(v[i].x);
        y[i] = (int)floor(v[i].y);
        double dx = v[i].x - x[i] - .5, dy = v[i].y - y[i] - .5;
        if (fabs(dx) >= .5 - p->margin || fabs(dy) >= .5 - p->margin) return full_outline(p, v);
    }
    double length[2] = {(box.x1 - box.x0) * p->scale, (box.y1 - box.y0) * p->scale};
#endif
#endif
#ifndef EMIPDF_NO_STRIP
    for (int i = 0; i < 4; ++i) {
        int j = (i + 1) & 3;
        if (abs(x[j] - x[i]) + abs(y[j] - y[i]) > 256) return full_outline(p, v);
        if (x[i] != x[j] && y[i] != y[j]) {
            if (!clear_strip(v[i], v[j], x[i], y[i], x[j], y[j], (.5 * p->width + 1e-8) * length[i & 1]))
                return full_outline(p, v);
        }
    }
    for (int i = 0; i < 4; ++i) {
        int j = (i + 1) & 3;
        if (!plain_strip(p, v[i], v[j], x[i], y[i], x[j], y[j], p->width * length[i & 1])) return false;
    }
    return true;
#else
    return full_outline(p, v);
#endif
}

static inline bool outline(Piece *p, const Polygon *poly)
{
    if (p->unordered) return true;
    Box box;
    if (certify(&p->rows, poly, p->radius, &box)) return draw_box(p, box);
    p->unordered = true;
    return p->recover;
}

static Micro metrics(Arena *arena, Face *face, Byte ch, Matrix basis)
{
    Glyph glyph;
    size_t i = 0;
    Micro g = {0};
    if (font_glyph(face, (Bytes){&ch, 1}, &i, &glyph)) {
        g.advance = glyph.advance;
        g.valid = micro_prepare(&g, arena, glyph.path, basis);
    }
    return g;
}

// Larger glyphs use finite differences of the two-dimensional area
// function. Marginals supply the right and bottom edges. Each interior
// grid vertex requires at most one joint integral.
static bool wide_glyph(Piece *p, const Micro *g, double x, double y, double s, int a, int b, double x1, double y1,
                       const Color *color)
{
    if (!(s > 0 && x1 <= a + 6 && y1 <= b + 6)) return false;
    int nx = (int)ceil(x1) - a, ny = (int)ceil(y1) - b;
    double prior[6] = {0};
    for (int j = 0; j < ny; ++j) {
        double dy = (b + j + 1 - y) / s;
        double left = 0;
        for (int i = 0; i < nx; ++i) {
            double dx = (a + i + 1 - x) / s;
            double v;
            if (j + 1 == ny) v = i + 1 == nx ? g->area : micro_cut(g, 0, dx);
            else v = i + 1 == nx ? micro_cut(g, 1, dy) : micro_corner(g, dx, dy);
            double row = v - prior[i];
            if (!put(p, a + i, b + j, s * s * (row - left), color)) return false;
            prior[i] = v;
            left = row;
        }
    }
    return true;
}

// The projected support, not just the centroid, must fit in the
// receiving pixel. An edge cut uses the glyph's marginal area. At
// a corner the joint integral supplies the fourth independent term.
static inline bool glyph_ink(Piece *p, const Micro *g, double x, double y, double s, const Color *color)
{
    if (!g->area) return true;
    double x0 = x + s * g->box.x0, x1 = x + s * g->box.x1;
    double y0 = y + s * g->box.y0, y1 = y + s * g->box.y1;
    if (x1 <= 0 || y1 <= 0 || x0 >= p->w || y0 >= p->h) return true;
    if (!(x0 > -6 && y0 > -6 && x0 < p->w && y0 < p->h)) return false;
    int a = (int)floor(x0), b = (int)floor(y0);
    if (x1 > a + 2 || y1 > b + 2) return wide_glyph(p, g, x, y, s, a, b, x1, y1, color);
    double k = s * s, total = k * g->area;
    if (x1 <= a + 1) {
        if (y1 <= b + 1) return put(p, a, b, total, color);
        double h = k * micro_cut(g, 1, (b + 1 - y) / s);
        return put(p, a, b, h, color) && put(p, a, b + 1, total - h, color);
    }
    double dx = (a + 1 - x) / s;
    double w = k * micro_cut(g, 0, dx);
    if (y1 <= b + 1) return put(p, a, b, w, color) && put(p, a + 1, b, total - w, color);
    double dy = (b + 1 - y) / s;
    double h = k * micro_cut(g, 1, dy);
    double both = k * micro_corner(g, dx, dy);
    return put(p, a, b, both, color) && put(p, a + 1, b, h - both, color) && put(p, a, b + 1, w - both, color) &&
           put(p, a + 1, b + 1, total - w - h + both, color);
}

// A repeated dashed contour is a small nonzero-fill shape. Compile
// its real stroke (including caps, joins, dash phase and starting
// vertex) once. A hit requires identical relative coordinates, not
// merely matching dimensions. All contours in a piece share a pen
// and linear transform.
typedef struct DashContour {
    struct DashContour *next;
    Polygon key;
    Micro ink;
} DashContour;

static bool dashed_outline(Piece *p, const Polygon *poly)
{
    Box box;
    const Pen *pen = p->dashed;
    double radius = p->radius * (pen->cap == 2 ? 1.4142135623730951 : 1);
    if (!certify(&p->rows, poly, radius, &box)) return false;
    Point a = poly->p[0], origin = map(p->m, a.x, a.y);
    if (!(fabs(origin.x) < 1e7 && fabs(origin.y) < 1e7)) return false;
    Polygon key;
    key.n = poly->n;
    for (int i = 0; i < key.n; ++i) key.p[i] = (Point){poly->p[i].x - a.x, poly->p[i].y - a.y};
    DashContour **link = &p->contours;
    while (*link && ((*link)->key.n != key.n || memcmp((*link)->key.p, key.p, key.n * sizeof(Point))))
        link = &(*link)->next;
    DashContour *cur = *link;
    if (cur) *link = cur->next;
    else {
        if (p->compiled++ >= 64 || !stroke_outline) return false;
        cur = take(&p->arena, 1, sizeof *cur);
        if (!cur) return false;
        cur->key.n = key.n;
        memcpy(cur->key.p, key.p, key.n * sizeof(Point));
        cur->ink = (Micro){0};
        Vertex v[MAX_SIDES + 1];
        for (int i = 0; i < key.n; ++i) v[i] = (Vertex){key.p[i], i ? LINE : MOVE};
        v[key.n] = (Vertex){key.p[0], CLOSE};
        Matrix basis = p->m;
        basis.e = basis.f = 0;
        Builder paint = {0};
        bool ok = stroke_outline(&paint, (Path){v, key.n + 1}, basis, *pen, fmin(.002, p->width / 16)) &&
                  micro_prepare(&cur->ink, &p->arena, view_path(&paint), IDENTITY);
        clear_path(&paint);
        if (!ok) return false;
    }
    cur->next = p->contours;
    p->contours = cur;
    return glyph_ink(p, &cur->ink, origin.x, origin.y, 1, NULL);
}

typedef struct {
    uint64_t word;
    double size, advance, alpha;
    Point lo, hi;
    bool valid;
} Prefix;

static bool paint_label(Piece *p, Label label, Prefix *cached)
{
#ifdef EMIPDF_NO_PREFIX
    cached = NULL;
#endif
    const Batch *batch = p->batch;
    if (!label.size) return true;
    Matrix m = concat(p->m, label.text);
    double size = label.size * normalize_text(&label.text);
    if (!same_text(batch->text, label.text)) return false;
    m.e += m.c * batch->rise;
    m.f += m.d * batch->rise;
    m.a *= label.size * batch->hscale;
    m.b *= label.size * batch->hscale;
    m.c *= label.size;
    m.d *= label.size;
    if (!matrix_ok(m) || fabs(m.a) + fabs(m.b) > 4 || fabs(m.c) + fabs(m.d) > 4) return false;
    bool spacing = batch->char_space || batch->word_space;
    if (spacing || label.size < 0) cached = NULL;
    double offset = 0;
    size_t i = 0;
    if (cached && label.string.len >= sizeof cached->word) {
        uint64_t word;
        memcpy(&word, label.string.data, sizeof word);
        if (!cached->valid || word != cached->word || size != cached->size) {
            Prefix f = {
                .word = word, .size = size, .valid = true, .lo = {INFINITY, INFINITY}, .hi = {-INFINITY, -INFINITY}};
            for (size_t j = 0; j < sizeof word; ++j) {
                const Micro *g = p->glyphs + label.string.data[j];
                if (!g->valid) return false;
                double x = m.a * f.advance, y = m.b * f.advance;
                double x0 = x + size * g->box.x0, x1 = x + size * g->box.x1;
                double y0 = y + size * g->box.y0, y1 = y + size * g->box.y1;
                if (f.lo.x > x0) f.lo.x = x0;
                if (f.hi.x < x1) f.hi.x = x1;
                if (f.lo.y > y0) f.lo.y = y0;
                if (f.hi.y < y1) f.hi.y = y1;
                f.advance += g->advance;
                f.alpha += size * size * g->area;
            }
            *cached = f;
        }
        double x = floor(m.e + cached->lo.x), y = floor(m.f + cached->lo.y);
        if (x == floor(m.e + cached->hi.x) && y == floor(m.f + cached->hi.y)) {
            // Merge more adjacent glyphs while their entire supports
            // stay inside this same pixel. An edge cut always leaves
            // the rest of the label for the general integrator.
            i = sizeof word;
            offset = cached->advance;
            double alpha = cached->alpha;
            double px = m.e - x, py = m.f - y;
            while (i < label.string.len) {
                const Micro *g = p->glyphs + label.string.data[i];
                if (!g->valid) return false;
                double u = px + m.a * offset, v = py + m.b * offset;
                if ((u + size * g->box.x0 < 0) | (u + size * g->box.x1 > 1) | (v + size * g->box.y0 < 0) |
                    (v + size * g->box.y1 > 1))
                    break;
                offset += g->advance;
                alpha += size * size * g->area;
                ++i;
            }
            if (x >= 0 && x < p->w && y >= 0 && y < p->h && !put(p, (int)x, (int)y, alpha, NULL)) return false;
        }
    }
    for (size_t j = i; j < label.string.len; ++j) {
        const Micro *g = p->glyphs + label.string.data[j];
        if (!g->valid || size < 0 || !glyph_ink(p, g, m.e + m.a * offset, m.f + m.b * offset, size, NULL)) return false;
        offset += g->advance;
        if (spacing) {
            double advance = batch->char_space;
            if (label.string.data[j] == ' ') advance += batch->word_space;
            offset += advance / label.size;
            if (!isfinite(offset)) return false;
        }
    }
    return true;
}

#ifdef VECTOR_DECIMALS
// Record a parsed label with constant font, scale and orientation.
// Permit variation only in the two coordinates and the digit positions
// inside the literal string. Comments and uncommon formats stay with
// the label parser.
enum { LABEL_BYTES = 256 };
typedef struct {
    Byte low[LABEL_BYTES], span[LABEL_BYTES];
    int length, content, at[2];
    const signed char *mask[2];
    Label model;
    unsigned misses, hits;
    Box box;
    double mass[128], scale;
    Point origin[LABEL_BYTES];
    bool bounded, tabular;
} LabelLayout;

// For repeated labels form an envelope over all admissible digits,
// including the full range of advances up to each character. Only
// when that entire envelope fits one pixel may we skip the cuts.
static void envelope(LabelLayout *l, const Piece *p)
{
    const Batch *b = p->batch;
    Label v = l->model;
    if (b->rise || b->char_space || b->word_space || !(v.size > 0) || !same_text(b->text, v.text)) return;
    Matrix m = concat(p->m, v.text);
    double scale = v.size * normalize_text(&v.text);
    double dx = m.a * v.size * b->hscale, dy = m.b * v.size * b->hscale;
    if (!(fabs(dx) + fabs(dy) <= 1 && (fabs(m.c) + fabs(m.d)) * v.size <= 1)) return;
    double start = 0, end = 0;
    Box box = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    // Collect the digit advances and extents only once. The same
    // envelope applies to every variable position in this string.
    Box digits = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    double small = INFINITY, large = -INFINITY;
    l->scale = scale;
    l->tabular = true;
    for (size_t j = 0; j < v.string.len; ++j) {
        Byte c = v.string.data[j];
        Box ink;
        double low, high;
        if (digit(c)) {
            if (small == INFINITY) {
                for (unsigned k = '0'; k <= '9'; ++k) {
                    const Micro *g = p->glyphs + k;
                    if (!g->valid) return;
                    l->mass[k] = scale * scale * g->area;
                    if (g->advance < small) small = g->advance;
                    if (g->advance > large) large = g->advance;
                    if (g->box.x0 < digits.x0) digits.x0 = g->box.x0;
                    if (g->box.x1 > digits.x1) digits.x1 = g->box.x1;
                    if (g->box.y0 < digits.y0) digits.y0 = g->box.y0;
                    if (g->box.y1 > digits.y1) digits.y1 = g->box.y1;
                }
            }
            ink = digits;
            low = small;
            high = large;
            if (small != large) l->tabular = false;
        } else {
            const Micro *g = p->glyphs + c;
            if (!g->valid) return;
            l->mass[c] = scale * scale * g->area;
            low = high = g->advance;
            ink = g->box;
        }
        l->origin[j] = (Point){dx * start, dy * start};
        double x0 = dx * (dx < 0 ? end : start) + scale * ink.x0;
        double x1 = dx * (dx < 0 ? start : end) + scale * ink.x1;
        double y0 = dy * (dy < 0 ? end : start) + scale * ink.y0;
        double y1 = dy * (dy < 0 ? start : end) + scale * ink.y1;
        if (x0 < box.x0) box.x0 = x0;
        if (x1 > box.x1) box.x1 = x1;
        if (y0 < box.y0) box.y0 = y0;
        if (y1 > box.y1) box.y1 = y1;
        start += low;
        end += high;
    }
    if (nonempty(box) && box.x1 - box.x0 < 2 && box.y1 - box.y0 < 2) {
        l->box = (Box){box.x0 - 1e-10, box.y0 - 1e-10, box.x1 + 1e-10, box.y1 + 1e-10};
        l->bounded = true;
    }
}

// Across a single pixel edge the label's two coverages are determined
// by just one marginal. With tabular figures all glyph origins are
// already known, including for varying strings. Integrate only the
// glyphs actually cut, and write the two sums once per label.
static inline bool label_edge(Piece *p, const LabelLayout *l, const Label *v, int x, int y, double edge, int axis)
{
    double total = 0, part = 0, s = l->scale;
    for (size_t i = 0; i < v->string.len; ++i) {
        Byte c = v->string.data[i];
        double mass = l->mass[c];
        const Micro *g = p->glyphs + c;
        double d = edge - (axis ? l->origin[i].y : l->origin[i].x);
        double lo = axis ? g->box.y0 : g->box.x0;
        double hi = axis ? g->box.y1 : g->box.x1;
        total += mass;
        if (d >= s * hi) part += mass;
        else if (d > s * lo && mass) part += s * s * micro_cut(g, axis, d / s);
    }
    return put(p, x, y, part, NULL) && put(p, x + !axis, y + axis, total - part, NULL);
}

static inline bool label_pixel(Piece *p, const LabelLayout *l, const Label *v)
{
    Point q = map(p->m, v->text.e, v->text.f);
    double x = floor(q.x + l->box.x0), y = floor(q.y + l->box.y0);
    double right = q.x + l->box.x1, bottom = q.y + l->box.y1;
    if (right <= 0 || bottom <= 0 || x >= p->w || y >= p->h) return true;
    if (right < x + 1 && bottom < y + 1) {
        double ink = 0;
        for (size_t i = 0; i < v->string.len; ++i) ink += l->mass[v->string.data[i]];
        return put(p, (int)x, (int)y, ink, NULL);
    }
    if (!l->tabular) return false;
    if (right < x + 2 && bottom < y + 1) return label_edge(p, l, v, (int)x, (int)y, x + 1 - q.x, 0);
    if (right < x + 1 && bottom < y + 2) return label_edge(p, l, v, (int)x, (int)y, y + 1 - q.y, 1);
    return false;
}

static void label_fit(LabelLayout *l, const LabelHead *head, Label v, const Byte *start, const Byte *end)
{
    size_t len = (size_t)(end - start);
    if (++l->misses > 4 && (l->misses & 15)) return;
    if (len < 32 || len > LABEL_BYTES || !head->raw.len || head->raw.len >= (size_t)(v.string.data - start) ||
        memcmp(start, head->raw.data, head->raw.len) || memchr(start, '%', len))
        return;
    l->length = 0;
    memcpy(l->low, start, len);
    memset(l->span, 0, len);
    const Byte *p = start + head->raw.len;
    for (int j = 0; j < 2; ++j) {
        while (p < end && white(*p)) ++p;
        const Byte *q = p;
        while (p < end && digit(*p)) ++p;
        unsigned a = (unsigned)(p - q), b = 0;
        if (p < end && *p == '.') {
            const Byte *frac = ++p;
            while (p < end && digit(*p)) ++p;
            b = (unsigned)(p - frac);
        }
        if (!a || a > 7 || b > 8 || p >= end || !white(*p)) return;
        l->at[j] = (int)(q - start);
        l->mask[j] = selectors[a][b];
        for (; q < p; ++q)
            if (digit(*q)) {
                l->low[q - start] = '0';
                l->span[q - start] = 9;
            }
    }
    l->content = (int)(v.string.data - start);
    for (size_t j = 0; j < v.string.len; ++j)
        if (digit(v.string.data[j])) {
            l->low[l->content + j] = '0';
            l->span[l->content + j] = 9;
        }
    l->model = v;
    l->bounded = false;
    l->hits = 0;
    l->length = (int)len;
}

static inline bool label_next(LabelLayout *l, Lexer *s, Label *v)
{
    const Byte *p = s->p;
    if (!l->length || s->end - p < l->length + 16 || !delim(p[l->length]) ||
        !match_ranges(p, l->low, l->span, l->length))
        return false;
    double xy[2];
    aligned_pair(xy, p + l->at[0], p + l->at[1], l->mask[0], l->mask[1]);
    *v = l->model;
    v->text.e = xy[0];
    v->text.f = xy[1];
    v->string.data = p + l->content;
    s->p += l->length;
    l->misses = 0;
    return true;
}
#endif

static bool paint_piece(Piece *p)
{
    Lexer s = p->range;
    const Byte *last = NULL;
    if (p->batch->kind == LABELS) {
        LabelHead prior = {0};
        Prefix prefix = {0};
        Byte scratch[1024];
#if defined(VECTOR_DECIMALS) && !defined(EMIPDF_NO_LAYOUT)
        LabelLayout line = {0};
#endif
        for (;;) {
            if (!spaces(&s)) return false;
            if (s.p == s.end) {
                p->last = last;
                return true;
            }
            const Byte *start = s.p;
            Label l;
            LabelHead *head = &prior;
#ifdef EMIPDF_NO_LAYOUT
            head = NULL;
#endif
#if defined(VECTOR_DECIMALS) && !defined(EMIPDF_NO_LAYOUT)
            if (label_next(&line, &s, &l)) {
#ifndef EMIPDF_NO_PREFIX
                if (++line.hits == 5) envelope(&line, p);
                if (line.bounded && label_pixel(p, &line, &l)) {
                    last = start;
                    ++p->records;
                    continue;
                }
#endif
            } else
#endif
            {
                if (!label(&s, &l, p->batch->font, head, scratch)) {
                    p->last = last;
                    p->stop = start;
                    return true;
                }
#if defined(VECTOR_DECIMALS) && !defined(EMIPDF_NO_LAYOUT)
                if (l.string.data != scratch) label_fit(&line, head, l, start, s.p);
#endif
            }
            if (!paint_label(p, l, &prefix)) {
                p->failed = start;
                return false;
            }
            last = start;
            ++p->records;
        }
    }
    Layout layout = {0};
    bool color = p->batch->kind == POLYGONS;
    for (;;) {
        if (!spaces(&s)) return false;
        if (s.p == s.end) {
            p->last = last;
            return true;
        }
        const Byte *start = s.p;
        Record r;
        bool ok = false;
#ifndef EMIPDF_NO_LAYOUT
        ok = layout_next(&layout, &s, r.shape.p, &r.shape.n, color ? &r.color : NULL);
#else
        (void)layout;
        (void)color;
#endif
        if (!ok) {
            ok = record(&s, p->batch, &r, true);
            if (!ok && color) {
                p->last = last;
                p->stop = start;
                return true;
            }
            if (!ok && p->recover) {
                s.p = start;
                if (!other_contour(&s, NULL)) return false;
                p->unordered = true;
                last = start;
                ++p->records;
                continue;
            }
#ifndef EMIPDF_NO_LAYOUT
            if (ok) layout_fit(&layout, (Bytes){start, (size_t)(s.p - start)}, r.shape.p, r.shape.n, color);
#else
            (void)start;
#endif
        }
        if (ok) {
            switch (p->batch->kind) {
            case POLYGONS: ok = polygon(p, &r, s.p[-1] == '*'); break;
            case OUTLINES: ok = p->dashed ? dashed_outline(p, &r.shape) : outline(p, &r.shape); break;
            case LABELS: ok = paint_label(p, r.label, NULL); break;
            }
        }
        if (!ok) {
            if (color) p->failed = start;
            return false;
        }
        last = start;
        ++p->records;
    }
}

void chunk_release(Chunk *chunk)
{
    if (chunk && atomic_fetch_sub_explicit(&chunk->readers, 1, memory_order_acq_rel) == 1)
        flate_recycle(chunk->flow, &chunk->bytes);
}

static bool process(void *arg, int job, int slot)
{
    (void)slot;
    Pass *pass = arg;
    Piece *piece = pass->pieces + job;
    bool ok = paint_piece(piece);
    if (!ok && piece->failed && piece->failed > pass->pieces[0].range.p) {
        // A syntactically valid outlier (for example a large glyph)
        // may have deposited partial ink. Rebuild only this worker's
        // prefix, never including the offending record. On replay the
        // interpreter will see it with the original graphics state.
        const Byte *stop = piece->failed;
        reset(&piece->arena);
        forget(piece);
        int ny = (piece->h + TILE - 1) / TILE;
        memset(piece->tiles, 0, (size_t)piece->nx * ny * sizeof(void *));
        piece->records = piece->large_cells = 0;
        piece->touched = 0;
        piece->noting = false;
        piece->range.end = stop;
        ok = paint_piece(piece);
        piece->stop = stop;
    }
    if (piece->stop && piece->chunk) atomic_store_explicit(&piece->chunk->interrupted, true, memory_order_release);
    chunk_release(piece->chunk);
    return ok;
}

static bool merge(void *arg, int tile, int slot)
{
    (void)slot;
    Pass *pass = arg;
    int w = pass->im->w, h = pass->im->h, nx = pass->sources[0]->nx;
    int x0 = (tile % nx) * TILE, y0 = (tile / nx) * TILE;
    Box clip = pass->window;
    if (pass->clipped && (x0 >= clip.x1 || y0 >= clip.y1 || x0 + TILE <= clip.x0 || y0 + TILE <= clip.y0)) return true;
    bool cut = pass->clipped && !contains(clip, (Box){x0, y0, x0 + TILE, y0 + TILE});
    void *stack[MAX_PIECES];
    int n = 0;
    for (int i = 0; i < pass->n; ++i) {
        void *t = pass->sources[i]->tiles[tile];
        if (t) stack[n++] = t;
    }
    if (!n) return true;
    BatchKind kind = pass->sources[0]->batch->kind;
    bool colors = kind == POLYGONS || kind == RASTERS || kind == COMBINED || kind == DECODED_TEXT;
    for (int j = 0; j < TILE && y0 + j < h; ++j) {
        Byte *ptr = pass->im->data + ((size_t)(y0 + j) * w + x0) * 3;
        for (int i = 0; i < TILE && x0 + i < w; ++i, ptr += 3) {
            Cell c;
            if (colors) {
                c = ((Cell *)stack[0])[j * TILE + i];
                for (int k = 1; k < n; ++k) {
                    Cell q = ((Cell *)stack[k])[j * TILE + i];
                    float inv = 1 - q.a;
                    c = (Cell){c.r * inv + q.r, c.g * inv + q.g, c.b * inv + q.b, c.a * inv + q.a};
                }
            } else {
                c.a = ((float *)stack[0])[j * TILE + i];
                for (int k = 1; k < n; ++k) c.a += ((float *)stack[k])[j * TILE + i];
                c.a *= pass->gain;
                if (c.a > 1) c.a = 1;
                c.r = pass->ink.r * c.a;
                c.g = pass->ink.g * c.a;
                c.b = pass->ink.b * c.a;
            }
            if (!c.a) continue;
            if (pass->mask) {
                unsigned k = pass->mask[(size_t)(y0 + j) * w + x0 + i];
                if (!k) continue;
                float alpha = k / 255.f;
                c.r *= alpha;
                c.g *= alpha;
                c.b *= alpha;
                c.a *= alpha;
            } else if (cut) {
                double x = x0 + i, y = y0 + j;
                double dx = fmin(x + 1, clip.x1) - fmax(x, clip.x0);
                double dy = fmin(y + 1, clip.y1) - fmax(y, clip.y0);
                if (dx <= 0 || dy <= 0) continue;
                float k = (float)(dx * dy);
                c.r *= k;
                c.g *= k;
                c.b *= k;
                c.a *= k;
            }
            ptr[0] = channel(c.r + pass->linear[ptr[0]] * (1 - c.a));
            ptr[1] = channel(c.g + pass->linear[ptr[1]] * (1 - c.a));
            ptr[2] = channel(c.b + pass->linear[ptr[2]] * (1 - c.a));
        }
    }
    return true;
}

typedef struct Letter {
    struct Letter *next;
    Path path;
    Matrix basis;
    Micro ink;
} Letter;

typedef struct Stage {
    struct Stage *next;
    struct Stage *chain_head, *chain_tail, *chain_next, *fold_next;
    Ticket *tickets;
    int ntickets;
    Face *face;
    Micro *metrics;
    Matrix basis;
    Pass pass;
    int accepted;
    Pen pen;
    Scene *form;
    bool proof, folded, head_ready;
    Scene *owner;
    bool adjusted;
    Frame image;
    Letter *letters;
} Stage;

static bool fold_piece(Piece *acc, Piece *src)
{
    if (!spread(acc)) return false;
    int nt = acc->nx * ((acc->h + TILE - 1) / TILE);
    bool colors = acc->batch->kind == POLYGONS || acc->batch->kind == RASTERS || acc->batch->kind == COMBINED;
    size_t tbytes = TILE * TILE * (colors ? sizeof(Cell) : sizeof(float));
    for (int t = 0; t < nt; ++t) {
        void *st = src->tiles[t];
        if (!st) continue;
        void *dt = acc->tiles[t];
        if (!dt) {
            dt = take(&acc->arena, tbytes, 1);
            if (!dt) return false;
            memcpy(dt, st, tbytes);
            acc->tiles[t] = dt;
        } else if (colors) {
            Cell *dst = dt;
            const Cell *q = st;
            for (int k = 0; k < TILE * TILE; ++k) {
                float inv = 1.f - q[k].a;
                dst[k].r = dst[k].r * inv + q[k].r;
                dst[k].g = dst[k].g * inv + q[k].g;
                dst[k].b = dst[k].b * inv + q[k].b;
                dst[k].a = dst[k].a * inv + q[k].a;
            }
        } else {
            float *dst = dt;
            const float *q = st;
            for (int k = 0; k < TILE * TILE; ++k) dst[k] += q[k];
        }
    }
    if (src->noting && !paint_notes(acc, src)) return false;
    acc->records += src->records;
    if (acc->batch->kind == OUTLINES) {
        if (acc->unordered || src->unordered || !acc->rows.any || !src->rows.any ||
            !extend(&acc->rows, src->rows.first) || (src->rows.direction && !extend(&acc->rows, src->rows.last)))
            acc->unordered = true;
        if (src->rows.gap < acc->rows.gap) acc->rows.gap = src->rows.gap;
    }
    reset(&src->arena);
    forget(src);
    mem_free(src->tiles);
    src->tiles = NULL;
    return true;
}

static bool stage_tickets_ready(Pool *pool, Stage *st, bool block)
{
    if (!st->tickets || st->ntickets <= 0) return false;
    if (!block) {
        for (int i = 0; i < st->ntickets; ++i)
            if (!ready(pool, st->tickets + i)) return false;
    }
    for (int i = 0; i < st->ntickets; ++i)
        if (!receive_ticket(pool, st->tickets + i)) return false;
    for (int i = 0; i < st->pass.n; ++i)
        if (st->pass.pieces[i].stop) return false;
    return true;
}

static bool fold_chain(Pool *pool, Stage *head, bool wait_one)
{
    if (!head || !head->tickets) return false;
    bool progress = false;
    if (!head->head_ready) {
        if (!stage_tickets_ready(pool, head, wait_one)) return false;
        Piece *acc = head->pass.pieces;
        for (int j = 1; j < head->pass.n; ++j)
            if (!fold_piece(acc, head->pass.pieces + j)) return false;
        head->pass.n = 1;
        head->accepted = 1;
        head->head_ready = true;
        progress = true;
        wait_one = false;
    }
    Piece *acc = head->pass.pieces;
    while (head->fold_next) {
        Stage *st = head->fold_next;
        if (!stage_tickets_ready(pool, st, wait_one)) break;
        for (int j = 0; j < st->pass.n; ++j)
            if (!fold_piece(acc, st->pass.pieces + j)) return progress;
        st->pass.n = 0;
        st->accepted = 0;
        st->folded = true;
        head->fold_next = st->chain_next;
        progress = true;
        wait_one = false;
    }
    return progress;
}

static void fold_ready_stages(Pool *pool, Scene *s)
{
    if (!pool) return;
    // As many as keep all threads busy while this one reads on.
    int limit = pool_threads(pool);
    if (limit < 2) limit = 2;
    for (;;) {
        int inflight = 0;
        Stage *oldest = NULL;
        for (Stage *q = s->stages; q; q = q->next) {
            if (q->chain_head == q && (!q->head_ready || q->fold_next)) fold_chain(pool, q, false);
        }
        for (Stage *q = s->stages; q; q = q->next) {
            if (!q->tickets || q->folded) continue;
            if (q != q->chain_head || !q->head_ready) ++inflight;
            if (q->chain_head == q && (!q->head_ready || q->fold_next)) oldest = q;
        }
        if (inflight < limit || !oldest) break;
        if (!fold_chain(pool, oldest, true)) break;
    }
}

static size_t piece_held(const Piece *p) { return p->arena.held + p->diary.held; }

// Micro tables depend on the exact four linear coefficients and
// the immutable path, never on the position, character code or ink.
bool batch_letter(Scene *s, Batch *run, Path path, Matrix m, Color color)
{
    if (!matrix_ok(m)) return false;
    Stage *stage = run->stage;
    if (!stage) {
        stage = take(&s->arena, 1, sizeof *stage);
        Piece *piece = take(&s->arena, 1, sizeof *piece);
        if (!stage || !piece) return false;
        int nx = (s->width + TILE - 1) / TILE, ny = (s->height + TILE - 1) / TILE;
        *piece = (Piece){.w = s->width,
                         .h = s->height,
                         .nx = nx,
                         .batch = run,
                         .tiles = mem_zero((size_t)nx * ny, sizeof *piece->tiles)};
        if (!piece->tiles) return false;
        *stage = (Stage){.pass = {.pieces = piece, .n = 1}, .next = s->stages, .accepted = 1, .basis = s->page.matrix};
        *run = (Batch){.stage = stage, .kind = DECODED_TEXT};
        s->stages = stage;
    }
    Piece *piece = stage->pass.pieces;
    const size_t before = piece_held(piece);
    Matrix basis = {m.a, m.b, m.c, m.d, 0, 0};
    Letter *item = stage->letters;
    for (; item; item = item->next)
        if (item->path.v == path.v && item->path.n == path.n && !memcmp(&item->basis, &basis, sizeof basis)) break;
    if (!item) {
        if (++piece->compiled > 96) return false;
        item = take(&piece->arena, 1, sizeof *item);
        if (!item) return false;
        *item = (Letter){.next = stage->letters, .path = path, .basis = basis};
        if (!micro_prepare(&item->ink, &piece->arena, path, basis)) return false;
        stage->letters = item;
    }
    const bool ok = glyph_ink(piece, &item->ink, m.e, m.f, 1, &color);
    s->batched += piece_held(piece) - before;
    return ok;
}

bool batch_bitmap(Scene *s, Batch *batch, Frame image)
{
    Stage *stage = take(&s->arena, 1, sizeof *stage);
    if (!stage || !adopt(&s->arena, image.data)) return false;
    *stage = (Stage){.image = image, .basis = s->page.matrix};
    *batch = (Batch){.stage = stage, .kind = SOLID_PAGE};
    return true;
}

// Keep tiles through the last complete record. An interruption is only
// reported on a parse failure, before touching a single pixel of that
// record. A rendering failure still rejects the entire speculative run.
static bool verified_prefix(Stage *stage, Batch *batch)
{
    const Byte *prev = NULL;
    for (int i = 0; i < stage->pass.n; ++i) {
        Piece *piece = stage->pass.pieces + i;
        if (piece->last) prev = piece->last;
        if (!piece->stop) continue;
        if (!prev || prev >= piece->stop || batch->kind == OUTLINES) return false;
        Lexer check = {prev, piece->stop};
        Record r;
        if (!record(&check, batch, &r, true)) return false;
        if (batch->kind == LABELS) batch->final_size = r.label.size;
        else batch->final_color = r.color;
        batch->code.len = (size_t)(piece->stop - batch->code.data);
        stage->accepted = i + (piece->records != 0);
        return stage->accepted > 0;
    }
    return true;
}

// A nested parser normally builds all the paths before placement.
// For a single large top-level form the final placement is known, so
// give the same streaming interpreter the composed matrix immediately.
static bool form_stage(Scene *s, Batch *batch, Matrix m)
{
    File *file = s->file;
    if (!file || s->nodes != 1 || s->decoded > 4096 || !name(get(file, s->page.object, "Type"), "Page")) return false;
    Obj form = resource(file, s->page.resources, "XObject", batch->font);
    Bytes raw;
    Matrix fm;
    Box box;
    // Normal source-over on plain marks is associative. A transparency
    // group with no knockout and no color conversion can be flattened.
    Obj group = get(file, form, "Group");
    if (group.kind) {
        Obj space = get(file, group, "CS"), knockout = get(file, group, "K");
        if (!name(get(file, group, "S"), "Transparency") || (space.kind && !name(space, "DeviceRGB")) ||
            (knockout.kind && !word(knockout, "false")))
            return false;
    }
    if (!name(get(file, form, "Subtype"), "Form") || field(form, "OC").kind || field(form, "Ref").kind ||
        !stream_payload(file, form, &raw) || raw.len < (512u << 10) || !read_matrix(get(file, form, "Matrix"), &fm) ||
        !read_box(get(file, form, "BBox"), &box))
        return false;
    Matrix abs = concat(concat(m, batch->text), fm);
    if (!matrix_ok(abs)) return false;
    if (!axial(abs)) {
        Matrix inv;
        Box frame = {0, 0, s->width, s->height};
        if (!invert(abs, &inv) || !contains(box, mapped_box(inv, frame))) return false;
    }
    // The probe can see a suffix of the program. Verify the complete
    // stream before assuming the default graphics and text state.
    Obj code = get(file, s->page.object, "Contents");
    if (code.kind == ARRAY) {
        Lexer parts = elements(code);
        code = resolve(file, object(&parts));
        if (token(&parts).kind) return false;
    }
    Buffer p = {0};
    Matrix outer;
    bool neutral = decode_stream(file, code, &p, 4096) &&
                   same_name(invocation(lexer(bytes(&p)), &outer), batch->font) &&
                   !memcmp(&outer, &batch->text, sizeof outer);
    discard(&p);
    if (!neutral) return false;
    Obj res = get(file, form, "Resources");
    if (!res.kind) res = s->page.resources;
    if (res.kind != DICT && res.kind != END) return false;
    Stage *stage = take(&s->arena, 1, sizeof *stage);
    Scene *child = take(&s->arena, 1, sizeof *child);
    if (!stage || !child) return false;
    *stage = (Stage){.form = child, .next = s->stages};
    batch->stage = s->stages = stage;
    Page page = {form, res, form, box, abs, s->width, s->height};
    if (interpret(child, file, s->fonts, &page, NULL, false, false, (Painter){0})) return true;
    if (!child->fragments) return false;
    scene_free(child);
    return interpret(child, file, s->fonts, &page, NULL, true, false, (Painter){0});
}

static bool form_paint(Pool *pool, Frame *im, Scene *child, Box clip)
{
    Program *p = &child->page;
    clip = intersect(clip, mapped_box(p->matrix, p->box));
    if (!nonempty(clip)) return true;
    List list = {0};
    bool ok = place(&list, p, p->matrix, clip);
    int first = 0;
    for (int i = 0; ok && i < list.n; ++i) {
        const Draw *d = list.v[i].draw;
        if (d->kind == BATCH) {
            ok = paint_over(pool, im, list.v + first, i - first, false, NULL) && batch_paint(pool, im, list.v + i);
            first = i + 1;
        } else if ((d->kind != FILL && d->kind != STROKE) || !plain(d->ink)) ok = false;
        else if (sweep_preferred && sweep_preferred(list.v + i)) {
            ok = paint_over(pool, im, list.v + first, i - first, false, NULL) && sweep_fill(pool, im, list.v + i);
            first = i + 1;
        }
    }
    if (ok && first < list.n) ok = paint_over(pool, im, list.v + first, list.n - first, false, NULL);
    mem_free(list.v);
    return ok;
}

// Some writers revisit a row, repeat a path or insert a different
// contour in a stroke. In that case the fast order proof is insufficient.
// Recover the rectangles, sort them and discard identical contours (a
// single stroke paints the union). Move all exceptional contours and
// any boxes touching them to one ordinary, jointly stroked path.
static int box_order(const void *pa, const void *pb)
{
    const Box *a = pa, *b = pb;
    if (a->y0 != b->y0) return a->y0 < b->y0 ? -1 : 1;
    if (a->x0 != b->x0) return a->x0 < b->x0 ? -1 : 1;
    if (a->y1 != b->y1) return a->y1 < b->y1 ? -1 : 1;
    return (a->x1 > b->x1) - (a->x1 < b->x1);
}

static inline Box padded(Box b, double r) { return (Box){b.x0 - r, b.y0 - r, b.x1 + r, b.y1 + r}; }

typedef struct {
    Piece **part;
    Box *boxes;
    size_t count;
    int jobs;
} Rebuild;

static bool redraw(void *arg, int job, int slot)
{
    (void)slot;
    Rebuild *work = arg;
    Piece *p = work->part[job];
    reset(&p->arena);
    memset(p->tiles, 0, (size_t)p->nx * ((p->h + TILE - 1) / TILE) * sizeof(void *));
    p->stroke_cells = 0;
    size_t lo = job * work->count / work->jobs;
    size_t hi = (job + 1) * work->count / work->jobs;
    for (size_t i = lo; i < hi; ++i)
        if (!draw_box(p, work->boxes[i])) return false;
    return true;
}

static bool irregular_stroke(Pool *pool, Piece *p, Pen pen, Builder *path)
{
    if (!path->n) return true;
    if (!paint_over || (size_t)p->w * p->h > (1u << 24)) return false;
    Draw d = {.kind = STROKE, .path = view_path(path), .pen = pen, .ink = {.alpha = 1}};
    Placed layer = {&d, p->m, IDENTITY, {0, 0, p->w, p->h}};
    Frame f = {.w = p->w, .h = p->h, .data = mem_new((size_t)p->w * p->h, 3)};
    if (!f.data) return false;
    bool ok = paint_over(pool, &f, &layer, 1, true, NULL);
    for (int j = 0; ok && j < p->h; ++j) {
        const Byte *row = f.data + (size_t)j * p->w * 3;
        for (int i = 0; i < p->w; ++i)
            if (row[3 * i] != 255 && !put(p, i, j, (255 - row[3 * i]) / 255., NULL)) {
                ok = false;
                break;
            }
    }
    mem_free(f.data);
    return ok;
}

static bool rebuild(Pool *pool, Piece **part, int jobs, Pen pen)
{
    size_t total = 0;
    for (int i = 0; i < jobs; ++i) {
        if (!part[i]->recover || part[i]->records > (1u << 22) - total) return false;
        total += part[i]->records;
    }
    Box *boxes = mem_new(total, sizeof *boxes);
    size_t cap = total < 8192 ? total : 8192;
    Box *extra = mem_new(cap, sizeof *extra);
    bool ok = false;
    Builder path = {0};
    if (!boxes || !extra) goto done;
    double r = pen.width * .5;
    size_t n = 0, exceptions = 0;
    for (int i = 0; i < jobs; ++i) {
        Lexer s = part[i]->range;
        Layout layout = {0};
        for (size_t k = 0; k < part[i]->records; ++k) {
            Polygon poly;
            if (!spaces(&s)) goto done;
            const Byte *start = s.p;
            if (!layout_next(&layout, &s, poly.p, &poly.n, NULL)) {
                if (subpath(&s, &poly, true))
                    layout_fit(&layout, (Bytes){start, (size_t)(s.p - start)}, poly.p, poly.n, false);
                else poly.n = 0;
            }
            Rows one = {0};
            if (poly.n && certify(&one, &poly, r, &boxes[n])) {
                ++n;
                continue;
            }
            if (exceptions == cap || path.n > 20000) goto done;
            int first = path.n;
            if (!poly.n) {
                s.p = start;
                if (!other_contour(&s, &path)) goto done;
                if (path.n == first + 1) {
                    path.n = first;
                    continue;
                }
            } else {
                for (int j = 0; j < poly.n; ++j) {
                    Point a = poly.p[j];
                    if (!vertex(&path, j ? LINE : MOVE, a.x, a.y)) goto done;
                }
                if (!close_path(&path)) goto done;
            }
            Box b = {INFINITY, INFINITY, -INFINITY, -INFINITY};
            for (int j = first; j < path.n; ++j) {
                Point a = path.v[j].p;
                b.x0 = fmin(b.x0, a.x);
                b.x1 = fmax(b.x1, a.x);
                b.y0 = fmin(b.y0, a.y);
                b.y1 = fmax(b.y1, a.y);
            }
            extra[exceptions++] = padded(b, r * fmax(2, pen.join ? 1 : pen.miter));
        }
        if (!spaces(&s) || s.p != s.end) goto done;
    }
    qsort(boxes, n, sizeof *boxes, box_order);
    Rows proof = {0};
    size_t used = 0;
    for (size_t i = 0; i < n;) {
        Box b = boxes[i++];
        while (i < n && !box_order(&b, boxes + i)) ++i;
        Box ink = padded(b, r);
        if (extend(&proof, ink)) boxes[used++] = b;
        else {
            if (exceptions == cap || !rectangle(&path, b.x0, b.y0, b.x1 - b.x0, b.y1 - b.y0)) goto done;
            extra[exceptions++] = ink;
        }
    }
    // Boxes in the proof are mutually disjoint. Moving one to the
    // other path therefore cannot require moving a second one.
    if (used * exceptions > (1u << 26)) goto done;
    n = 0;
    for (size_t i = 0; i < used; ++i) {
        Box b = boxes[i], ink = padded(b, r);
        size_t j = 0;
        while (j < exceptions && !nonempty(intersect(ink, extra[j]))) ++j;
        if (j == exceptions) boxes[n++] = b;
        else if (path.n > 20000 || !rectangle(&path, b.x0, b.y0, b.x1 - b.x0, b.y1 - b.y0)) goto done;
    }
    Rebuild work = {part, boxes, n, jobs};
    ok = parallel(pool, jobs, redraw, &work) && irregular_stroke(pool, *part, pen, &path);
done:
    clear_path(&path);
    mem_free(boxes);
    mem_free(extra);
    return ok;
}

static bool check_rows(Pool *pool, Piece **pieces, int n, Pen pen)
{
    Rows summary = {0};
    bool streaming = false;
    for (int i = 0; i < n; ++i)
        if (pieces[i]->chunk) streaming = true;
    for (int i = 0; i < n; ++i) {
        Piece *piece = pieces[i];
        Rows *rows = &piece->rows;
        if (piece->unordered || !rows->any || !extend(&summary, rows->first) ||
            (rows->direction && !extend(&summary, rows->last)))
            return streaming ? false : rebuild(pool, pieces, n, pen);
    }
    return true;
}

// A short label stream often uses very few of the printable codes.
// Find the exact set with the same decoder as the painter. A long or
// interrupted stream gets the complete table as before.
static bool label_set(const Batch *batch, bool used[128])
{
    if (batch->code.len > (1u << 20)) return false;
    Lexer src = lexer(batch->code);
    LabelHead prior = {0};
    Byte scratch[1024];
    for (;;) {
        spaces(&src);
        if (src.p == src.end) return true;
        Label l;
        if (!label(&src, &l, batch->font, &prior, scratch)) return false;
        for (size_t j = 0; j < l.string.len; ++j) used[l.string.data[j]] = true;
    }
}

static bool new_stage(Scene *s, Batch *batch, Matrix m, Pen pen, Chunk *chunk)
{
    if (!matrix_ok(m)) return false;
    if (batch->kind == FORM_RUN) {
        if (!s->file) return false;
        Obj xo = resource(s->file, s->page.resources, "XObject", batch->font);
        if (!name(get(s->file, xo, "Subtype"), "Form")) return false;
        return !chunk && form_stage(s, batch, m);
    }
    double scale = sqrt(fabs(determinant(m)));
    if (batch->kind == OUTLINES && !thin_pen(m, pen)) return false;
    Pool *pool = s->file ? file_pool(s->file) : NULL;
    if (chunk && !pool) return false;
    int w = s->width, h = s->height, nx = (w + TILE - 1) / TILE, ny = (h + TILE - 1) / TILE;
    size_t bytes = batch->code.len;
    if (!bytes) return false;
    int count = 1 + (int)(bytes / (chunk ? (8u << 20) : (3u << 20)));
    if (count > 64) count = 64;
    if (batch->kind == RASTERS || batch->kind == COMBINED) count = 1;
    if (chunk) fold_ready_stages(pool, s);
    Stage *prev_stage = s->stages;
    Stage *stage = take(&s->arena, 1, sizeof *stage);
    Piece *pieces = take(&s->arena, count, sizeof *pieces);
    Ticket *tickets = take(&s->arena, count, sizeof *tickets);
    if (!stage || !pieces || !tickets) return false;
    *stage = (Stage){
        .next = s->stages, .face = batch->face, .pass = {.pieces = pieces}, .owner = s, .pen = pen, .accepted = count};
    s->stages = batch->stage = stage;
    if (batch->kind == LABELS) {
        if (!batch->face) return false;
        Matrix basis = concat(m, batch->text);
        basis.e = basis.f = 0;
        basis.a *= batch->hscale;
        basis.b *= batch->hscale;
        stage->basis = basis;
        bool used[128] = {false};
        if (!label_set(batch, used))
            for (int i = 32; i <= 126; ++i) used[i] = true;
        for (Stage *q = stage->next; q; q = q->next) {
            if (q->face != batch->face || memcmp(&q->basis, &basis, sizeof basis)) continue;
            bool enough = true;
            for (int i = 32; i <= 126; ++i)
                if (used[i] && !q->metrics[i].valid) {
                    enough = false;
                    break;
                }
            if (enough) {
                stage->metrics = q->metrics;
                break;
            }
        }
        if (!stage->metrics) {
            stage->metrics = take(&s->arena, 128, sizeof(Micro));
            if (!stage->metrics) return false;
            memset(stage->metrics, 0, 128 * sizeof(Micro));
            for (int i = 32; i <= 126; ++i)
                if (used[i]) stage->metrics[i] = metrics(&s->arena, batch->face, (Byte)i, basis);
        }
    }
    const Byte *pos = batch->code.data, *end = pos + bytes;
    for (int j = 0; j < count; ++j) {
        const Byte *next = j + 1 == count ? end
                                          : boundary(batch->code.data + (j + 1) * (bytes / count), end, batch->kind);
        if (!next || next <= pos || (next < end && !delim(*next))) return false;
        Piece *piece = pieces + j;
        *piece = (Piece){.range = {pos, next},
                         .chunk = chunk,
                         .nx = nx,
                         .w = w,
                         .h = h,
                         .m = m,
                         .width = pen.width * scale,
                         .radius = pen.width * .5,
                         .glyphs = stage->metrics,
                         .batch = batch};
        if (batch->kind == OUTLINES) {
            piece->dashed = pen.dash ? &stage->pen : NULL;
            piece->recover = !pen.dash && s->file && paint_over;
            piece->scale = scale;
            double unit = piece->width * scale;
            if (fabs(m.a) > scale * 1e-5 && fabs(m.b) > scale * 1e-5 && fabs(m.c) > scale * 1e-5 &&
                fabs(m.d) > scale * 1e-5 && ((m.a * m.b > 0) != (m.c * m.d > 0))) {
                piece->slope[0] = (Point){unit / fabs(m.a), unit / fabs(m.b)};
                piece->slope[1] = (Point){unit / fabs(m.c), unit / fabs(m.d)};
                piece->parallel = m.a * m.b > 0;
            }
            piece->margin = piece->radius * pen_norm(m) + 1e-8;
            piece->round = pen.join == 1;
            double r = .5 * piece->width;
            if (piece->round) piece->trim = r * r * (1 - 0.78539816339744831);
            else if (pen.join == 2 || pen.miter < sqrt(2)) piece->trim = r * r * .5;
        }
        piece->tiles = mem_zero((size_t)nx * ny, sizeof(void *));
        if (!piece->tiles) return false;
        ++stage->pass.n;
        pos = next;
    }
    // Resource resolution and image decoding belong on the owner thread.
    if (batch->kind == COMBINED) return s->file && compound_stage(pieces, s, pen);
    if (batch->kind == RASTERS) return s->file && image_run(pieces, s);
    if (!chunk) {
        if (!parallel(pool, count, process, &stage->pass) || !verified_prefix(stage, batch)) return false;
        if (batch->kind == OUTLINES && s->file) {
            // A contiguous program is freed by the interpreter. It
            // contains this whole stroke, so finish the proof here.
            Piece *list[64];
            for (int i = 0; i < count; ++i) list[i] = pieces + i;
            if (!check_rows(pool, list, count, pen)) return false;
            stage->proof = true;
        }
        return true;
    }
    stage->tickets = tickets;
    stage->ntickets = count;
    if (prev_stage && prev_stage->chain_head && prev_stage->pass.pieces &&
        prev_stage->pass.pieces[0].batch->next == batch) {
        Stage *head = prev_stage->chain_head;
        stage->chain_head = head;
        head->chain_tail->chain_next = stage;
        head->chain_tail = stage;
        if (!head->fold_next) head->fold_next = stage;
    } else {
        stage->chain_head = stage;
        stage->chain_tail = stage;
    }
    atomic_fetch_add_explicit(&chunk->readers, count, memory_order_relaxed);
    for (int i = 0; i < count; ++i) submit(pool, tickets + i, process, &stage->pass, i, true);
    return true;
}

bool batch_stage(Scene *s, Batch *batch, Matrix m, Pen pen, Chunk *chunk)
{
    if (!new_stage(s, batch, m, pen, chunk)) return false;
    if (chunk) return true;  // still being painted, and folded into others later
    const Stage *stage = batch->stage;
    const Scene *form = stage->form;
    for (int j = 0; j < stage->pass.n; ++j) s->batched += piece_held(stage->pass.pieces + j);
    if (form) s->batched += form->arena.held + form->marks.held + form->batched;
    return true;
}

void batch_drop(Scene *s)
{
    for (Stage *stage = s->stages; stage; stage = stage->next) {
        if (stage->form) scene_free(stage->form);
        for (int j = 0; j < stage->pass.n; ++j) {
            Piece *piece = stage->pass.pieces + j;
            reset(&piece->arena);
            forget(piece);
            mem_free(piece->tiles);
        }
    }
    s->stages = NULL;
    s->batched = 0;
}

// A tilted rectangle or a freeform clip does not invalidate the
// decoded drawing. Rasterize the clip as a nonzero/even-odd fill on
// white and apply the resulting coverage once when merging the tiles.
// Rectangular parts of the chain are intersected before rasterization.
static bool clip_mask(Pool *pool, const Placed *op, Pass *pass)
{
    if (!paint_over) return false;
    int w = pass->im->w, h = pass->im->h;
    size_t cells = (size_t)w * h;
    if (cells > (1u << 24)) return false;
    Box window = intersect(op->bounds, (Box){0, 0, w, h});
    const Clip *shapes[32];
    int depth = 0, n = 0;
    for (const Clip *c = op->draw->clip; c; c = c->parent) {
        Matrix m = concat(op->base, c->ctm);
        if (!matrix_ok(m) || ++depth > 128) return false;
        Box b;
        if (axial(m) && path_box(c->path, &b)) window = intersect(window, clip_area(m, b));
        else {
            if (n == 32 || cells * (n + 1) > (1u << 26)) return false;
            shapes[n++] = c;
        }
    }
    if (!n) return false;
    Frame f = {.w = w, .h = h, .data = mem_new(cells, 3)};
    if (!f.data) return false;
    Byte *mask = mem_new(cells, 1);
    bool ok = mask != NULL;
    for (int i = 0; ok && i < n; ++i) {
        const Clip *c = shapes[i];
        Draw d = {.kind = FILL, .ink = {.alpha = 1}, .path = c->path, .even = c->even};
        Placed layer = {&d, concat(op->base, c->ctm), IDENTITY, window};
        ok = paint_over(pool, &f, &layer, 1, true, NULL);
        if (ok)
            for (size_t j = 0; j < cells; ++j) {
                unsigned k = 255 - f.data[3 * j];
                mask[j] = (Byte)(i ? (mask[j] * k + 127) / 255 : k);
            }
        // The window's fractional edge was included in the first fill.
        window = (Box){0, 0, w, h};
    }
    mem_free(f.data);
    if (!ok) {
        mem_free(mask);
        return false;
    }
    pass->mask = mask;
    return true;
}

// Give isolated fine rules at least one step of four-bit antialias
// contrast. Keep their true projected support and integrate first.
// Choose the stroke adjustment consistently across a drawing. When
// even the minimum visible rule would close gaps in the linework,
// preserve the actual ink density at every scale. Check the gaps
// between adjacent pieces as well as those within a worker's rows.
static void rule_contrast(Scene *s)
{
    const double minimum = THINNEST;
    bool separate = true;
    for (Draw *d = s->page.first; d; d = d->next) {
        if (d->kind != BATCH || d->batch->kind != OUTLINES) continue;
        Rows proof = {0};
        for (const Batch *b = d->batch; b; b = b->next) {
            Stage *stage = b->stage;
            for (int j = 0; j < stage->accepted; ++j) {
                Piece *p = stage->pass.pieces + j;
                Rows r = p->rows;
                if (p->unordered || !r.any || !extend(&proof, r.first) || (r.direction && !extend(&proof, r.last)))
                    separate = false;
                double gap = r.gap < proof.gap ? r.gap : proof.gap;
                if ((gap + 2 * p->radius) * p->scale < minimum) separate = false;
            }
        }
    }
    for (Draw *d = s->page.first; d; d = d->next) {
        if (d->kind != BATCH || d->batch->kind != OUTLINES) continue;
        Stage *stage = d->batch->stage;
        Piece *p = stage->pass.pieces;
        stage->adjusted = true;
        if (separate && !p->dashed && p->width < minimum && p->width >= UNSEEN)
            stage->pass.gain = (float)(minimum / p->width);
    }
}

bool batch_paint(Pool *pool, Frame *im, const Placed *op)
{
    const Draw *d = op->draw;
    const Batch *batch = d->batch;
    Box window;
    if (!batch || !plain(d->ink)) return false;
    bool rect = rectangular_clip(op, &window);
    if (!rect) window = op->bounds;
    if (!nonempty(window)) return true;
    if (batch->kind == DECODED_TEXT || batch->kind == SOLID_PAGE) {
        Matrix a = batch->stage->basis, b = op->ctm;
        if (!rect || a.a != b.a || a.b != b.b || a.c != b.c || a.d != b.d || a.e != b.e || a.f != b.f) return false;
    }
    if (batch->kind == DECODED_TEXT) {
        Piece *piece = batch->stage->pass.pieces;
        if (im->w != piece->w || im->h != piece->h) return false;
    }
    if (batch->kind == SOLID_PAGE) {
        Frame src = batch->stage->image;
        if (d->clip || src.w != im->w || src.h != im->h || !contains(window, (Box){0, 0, im->w, im->h})) return false;
        memcpy(im->data, src.data, (size_t)im->w * im->h * 3);
        return true;
    }
    if (batch->kind == FORM_RUN)
        return rect && batch->stage && batch->stage->form && form_paint(pool, im, batch->stage->form, window);
    int nx = (im->w + TILE - 1) / TILE, ny = (im->h + TILE - 1) / TILE;
    // Keep references only. The number of pieces depends on byte sizes
    // and fragment boundaries as well as the geometry.
    Piece *pieces[MAX_PIECES];
    Pass pass = {.sources = pieces,
                 .im = im,
                 .ink = d->ink.color,
                 .window = window,
                 .gain = 1,
                 .clipped = !contains(window, (Box){0, 0, im->w, im->h})};
    size_t total = 0;
    // The last pieces of a long page still wait for their turn.
    if (batch->stage && batch->stage->chain_head == batch->stage)
        while (batch->stage->fold_next && fold_chain(pool, batch->stage, false)) {}
    for (const Batch *b = batch; b; b = b->next) {
        Stage *stage = b->stage;
        if (!stage || stage->accepted > MAX_PIECES - pass.n) return false;
        total += b->code.len;
        for (int j = 0; j < stage->accepted; ++j) {
            Piece *piece = stage->pass.pieces + j;
            if (!spread(piece)) return false;
            pieces[pass.n++] = piece;
        }
    }
    if (batch->kind == OUTLINES) {
        Stage *stage = batch->stage;
        if (!stage->adjusted && stage->owner) rule_contrast(stage->owner);
        if (stage->pass.gain) pass.gain = stage->pass.gain;
        if (batch->stage->proof) {
            if (batch->next) return false;
        } else if (!check_rows(pool, pieces, pass.n, batch->stage->pen)) return false;
    }
    if (!rect && !clip_mask(pool, op, &pass)) return false;
    float linear[256];
    for (int i = 0; i < 256; ++i) linear[i] = i / 255.f;
    pass.linear = linear;
    bool ok = parallel(pool, nx * ny, merge, &pass);
    mem_free(pass.mask);
    (void)total;
    return ok;
}

// Tiny marks, painted one after another as they are read. Nothing is kept of
// them but the picture. A pixel holds the paint so far, each colour weighted
// with the exact area that it takes, and which of 64 cells have been painted.
// The cells only tell how much of the earlier paint a new mark covers.
enum {
    DUST_SIDE = 16,
    DUST_CELLS = DUST_SIDE * DUST_SIDE,
    DUST_SPAN = 32,
    DUST_CORNERS = 256,
    DUST_AREA = 1 << 24,
    DUST_WAIT = 16,
    DUST_TRAIL = DUST_CELLS
};
typedef float F4 __attribute__((vector_size(16)));
typedef float F8 __attribute__((vector_size(32)));
typedef int32_t I4 __attribute__((vector_size(16)));
typedef int32_t I8 __attribute__((vector_size(32)));
typedef uint16_t H4 __attribute__((vector_size(8)));
typedef uint8_t B8 __attribute__((vector_size(8)));
typedef int16_t S8 __attribute__((vector_size(16)));
typedef struct {
    H4 ink;
    uint64_t cells;
} Grain;  // ink[3] is the painted area
typedef struct {
    const Grain *at;
    unsigned line;
    uint64_t cells;
} Trail;
struct Dust {
    int w, h, across;
    size_t tiles;
    Byte *memory, *live;
    Grain *grain;
    Point *points;  // of a line
    int room;
    F4 ink;  // of a full pixel, with its opacity
    float opacity;
    bool apart;               // each mark comes from an operator of its own
    unsigned lines, line;     // but those of one line do not: which it is, or 0
    Trail trail[DUST_TRAIL];  // which cells it has painted lately
    struct {
        float x0, y0, x1, y1;
    } wait[DUST_WAIT];  // rectangles whose pixels are being fetched
    unsigned waiting, next;
    float share[65];  // 1/n
    float part[DUST_SPAN + 2][DUST_SPAN + 2];
    uint64_t cells[DUST_SPAN + 2][DUST_SPAN + 2];
};
static const uint64_t dust_rows[9] = {
    0, 0xff, 0xffff, 0xffffff, 0xffffffff, 0xffffffffff, 0xffffffffffff, 0xffffffffffffff, ~UINT64_C(0)};
#define EVERY_ROW UINT64_C(0x0101010101010101)

Dust *dust_new(int w, int h)
{
    if ((size_t)w * h > DUST_AREA) return NULL;
    Dust *d = mem_new(1, sizeof *d);
    if (!d) return NULL;
    *d = (Dust){.w = w, .h = h, .across = (w + DUST_SIDE - 1) / DUST_SIDE};
    d->tiles = (size_t)d->across * ((h + DUST_SIDE - 1) / DUST_SIDE);
    // Only tiles with marks in them ever take real memory.
    d->memory = mem_new(d->tiles * DUST_CELLS * sizeof(Grain) + 4096, 1);
    d->live = mem_zero(d->tiles, 1);
    if (!d->memory || !d->live) {
        dust_drop(d);
        return NULL;
    }
    d->grain = (Grain *)(((uintptr_t)d->memory + 4095) & ~(uintptr_t)4095);
    for (int i = 1; i <= 64; ++i) d->share[i] = 1.f / (float)i;
    return d;
}

void dust_drop(Dust *d)
{
    if (!d) return;
    mem_free(d->memory);
    mem_free(d->live);
    mem_free(d->points);
    mem_free(d);
}

static inline Grain *grain_at(Dust *d, int x, int y)
{
    size_t tile = (size_t)(y / DUST_SIDE) * d->across + x / DUST_SIDE;
    Grain *g = d->grain + tile * DUST_CELLS;
    if (!d->live[tile]) {
        d->live[tile] = 1;
        memset(g, 0, DUST_CELLS * sizeof *g);
    }
    return g + (y % DUST_SIDE) * DUST_SIDE + x % DUST_SIDE;
}

// A new mark takes an area of the pixel, and some of its cells. The earlier
// paint in those cells is as dense as it is in all cells that have any. But
// marks painted one by one cover no more of each other than two that lie
// anywhere in the pixel: the same thin line painted twice gets darker.
static inline void grain_add(Dust *d, Grain *g, float area, uint64_t cells)
{
    F4 ink = d->ink;
    float before = g->ink[3], hidden = 0;
    uint64_t both = g->cells & cells, own = 0;
    if (d->line) {
        const size_t i = (size_t)(g - d->grain);
        Trail *t = d->trail + i % DUST_TRAIL;
        if (t->at == g && t->line == d->line) own = t->cells;
        *t = (Trail){g, d->line, own | cells};
    }
    if (both) {
        float dense = before * 64 * d->share[__builtin_popcountll(g->cells)],
              part = d->share[__builtin_popcountll(cells)];
        if (dense > 65535) dense = 65535;
        hidden = dense * part * (float)__builtin_popcountll(both);
        if (d->apart) {
            float same = part * (float)__builtin_popcountll(both & own), most = dense * same + before * (1 - same);
            if (hidden > most) hidden = most;
        }
        hidden *= d->opacity * area;
        if (hidden > before) hidden = before;
    }
    // Nothing gets fuller than full.
    float over = before + area * ink[3] - 65535;
    if (hidden < over) hidden = over;
    g->cells |= cells;
    F4 v = __builtin_convertvector(__builtin_convertvector(g->ink, I4), F4);
    if (hidden > 0) v *= 1 - hidden / before;
    v += ink * area + .5f;
    g->ink = __builtin_convertvector(__builtin_convertvector(v, I4), H4);
}

// Which cells begin at or after a place in the pixel, by their centres.
static inline int cell_after(float v) { return (int)(8 * v + .5f); }

static void dust_box(Dust *d, float x0, float y0, float x1, float y1)
{
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > (float)d->w) x1 = (float)d->w;
    if (y1 > (float)d->h) y1 = (float)d->h;
    if (!(x0 < x1 && y0 < y1)) return;
    int left = (int)x0, top = (int)y0;
    for (int y = top; (float)y < y1; ++y) {
        float v0 = y0 > (float)y ? y0 - (float)y : 0, v1 = y1 < (float)(y + 1) ? y1 - (float)y : 1;
        uint64_t rows = dust_rows[cell_after(v1)] & ~dust_rows[cell_after(v0)];
        for (int x = left; (float)x < x1; ++x) {
            float u0 = x0 > (float)x ? x0 - (float)x : 0, u1 = x1 < (float)(x + 1) ? x1 - (float)x : 1;
            uint64_t cells = rows & EVERY_ROW * ((1u << cell_after(u1)) - (1u << cell_after(u0)));
            // What misses all centres still lies in some cell.
            if (!cells) cells = UINT64_C(1) << (8 * (int)(3.999f * (v0 + v1)) + (int)(3.999f * (u0 + u1)));
            grain_add(d, grain_at(d, x, y), (u1 - u0) * (v1 - v0), cells);
        }
    }
}

static void dust_ready(Dust *d)
{
    for (; d->waiting; --d->waiting) {
        unsigned i = (d->next - d->waiting) % DUST_WAIT;
        dust_box(d, d->wait[i].x0, d->wait[i].y0, d->wait[i].x1, d->wait[i].y1);
    }
}

// Tiny marks lie anywhere, and their pixels are seldom in a near cache. A
// rectangle is painted some later, when they have come.
bool dust_rect(Dust *d, const double v[4], Matrix m, Box clip, int way)
{
    double wide = m.a * v[2] + m.c * v[3], tall = m.b * v[2] + m.d * v[3], turn = v[2] * v[3];
    if (!axial(m) || !(fabs(wide) <= DUST_SPAN - 1 && fabs(tall) <= DUST_SPAN - 1) || !(turn * way > 0)) return false;
    Point p = map(m, v[0], v[1]);
    float x0 = (float)fmax(clip.x0, fmin(p.x, p.x + wide)), x1 = (float)fmin(clip.x1, fmax(p.x, p.x + wide));
    float y0 = (float)fmax(clip.y0, fmin(p.y, p.y + tall)), y1 = (float)fmin(clip.y1, fmax(p.y, p.y + tall));
    if (!(x0 < x1 && y0 < y1) || !(x0 >= 0 && y0 >= 0 && x0 < (float)d->w && y0 < (float)d->h)) {
        // Nothing to be seen, or only a part of it.
        if (!(p.x == p.x && p.y == p.y)) return false;
        dust_ready(d);
        dust_box(d, x0, y0, x1, y1);
        return true;
    }
    Grain *g = grain_at(d, (int)x0, (int)y0);
    __builtin_prefetch(g, 1);
    if ((int)y1 > (int)y0) __builtin_prefetch(g + DUST_SIDE, 1);
    if (d->waiting == DUST_WAIT) {
        unsigned i = (d->next - DUST_WAIT) % DUST_WAIT;
        dust_box(d, d->wait[i].x0, d->wait[i].y0, d->wait[i].x1, d->wait[i].y1);
        --d->waiting;
    }
    unsigned i = d->next++ % DUST_WAIT;
    d->wait[i].x0 = x0;
    d->wait[i].y0 = y0;
    d->wait[i].x1 = x1;
    d->wait[i].y1 = y1;
    ++d->waiting;
    return true;
}

// The integral of how much of a pixel lies right of a place at -u from its end.
static inline float right_of(float u)
{
    float c = u < 0 ? 0 : u < 1 ? u : 1;
    return .5f * c * c + (u > 1 ? u - 1 : 0);
}

typedef struct {
    float x, y;
} Corner;

// Count how often the sides go round each cell, in the eight lines of a row of
// pixels at once. For marks which cross or overlap themselves.
static void dust_rounds(Dust *d, const Corner *v, const int *ends, int contours, int w, int h, bool even)
{
    const F8 steps = {.0625f, .1875f, .3125f, .4375f, .5625f, .6875f, .8125f, .9375f};
    for (int y = 0; y < h; ++y) {
        S8 turns[8 * DUST_SPAN + 9], n = {0};
        memset(turns, 0, (size_t)(8 * w + 1) * sizeof *turns);
        for (int c = 0, i = 0; c < contours; ++c)
            for (int first = i; i < ends[c]; ++i) {
                Corner a = v[i], b = v[i + 1 < ends[c] ? i + 1 : first];
                int sign = 1;
                if (a.y > b.y) {
                    Corner t = a;
                    a = b;
                    b = t;
                    sign = -1;
                }
                if (a.y == b.y || b.y <= (float)y || a.y >= (float)(y + 1)) continue;
                F8 line = (float)y + steps, x = 8 * (a.x + (line - a.y) * ((b.x - a.x) / (b.y - a.y))) + .5f;
                x = (F8)((I8)x & (I8)(x > 0));
                I8 in = (I8)(line >= a.y) & (I8)(line < b.y), far = (I8)(x > (float)(8 * w));
                I8 k = __builtin_convertvector((F8)((I8)x & ~far), I8) | (far & (8 * w));
                for (int j = 0; j < 8; ++j)
                    if (in[j]) turns[k[j]][j] = (int16_t)(turns[k[j]][j] + sign);
            }
        for (int x = 0; x < w; ++x) {
            uint64_t cells = 0;
            for (int k = 0; k < 8; ++k) {
                n += turns[8 * x + k];
                S8 on = (S8)((even ? n & 1 : n) != 0);
                cells |= (uint64_t)__builtin_convertvector(on, B8) & EVERY_ROW << k;
            }
            d->cells[y][x] = cells;
            d->part[y][x] = (float)__builtin_popcountll(cells) / 64;
        }
    }
}

// One mark of any shape. The corners count from the pixel at (left,top).
static void dust_shape(Dust *d, const Corner *v, const int *ends, int contours, int left, int top, int w, int h,
                       bool even)
{
    const F8 steps = {.0625f, .1875f, .3125f, .4375f, .5625f, .6875f, .8125f, .9375f};
    for (int y = 0; y < h; ++y)
        for (int x = 0; x <= w + 1; ++x) {
            d->part[y][x] = 0;
            d->cells[y][x] = 0;
        }
    float total = 0;
    for (int c = 0, i = 0; c < contours; ++c)
        for (int first = i; i < ends[c]; ++i) {
            Corner a = v[i], b = v[i + 1 < ends[c] ? i + 1 : first];
            if (a.y == b.y) continue;
            float sign = 1;
            if (a.y > b.y) {
                Corner t = a;
                a = b;
                b = t;
                sign = -1;
            }
            total -= sign * (b.y - a.y) * (a.x + b.x);
            float slope = (b.x - a.x) / (b.y - a.y);
            for (int y = (int)a.y; (float)y < b.y; ++y) {
                // The piece in this row. The part and the cells right of it count.
                float ya = a.y > (float)y ? a.y : (float)y, yb = b.y < (float)(y + 1) ? b.y : (float)(y + 1);
                float xa = a.y >= (float)y ? a.x : a.x + (ya - a.y) * slope,
                      xb = b.y <= (float)(y + 1) ? b.x : a.x + (yb - a.y) * slope;
                float tall = sign * (yb - ya), lo = xa < xb ? xa : xb, hi = xa < xb ? xb : xa;
                uint64_t rows = dust_rows[cell_after(yb - (float)y)] & ~dust_rows[cell_after(ya - (float)y)];
                int k = lo > 0 ? (int)lo : 0;
                F8 line = a.x + ((float)y - a.y + steps) * slope;
                for (; k < w && (float)k <= hi; ++k) {
                    float end = (float)(k + 1);
                    if (hi - lo < .001f) {
                        float u = end - .5f * (lo + hi);
                        d->part[y][k] += tall * (u < 0 ? 0 : u < 1 ? u : 1);
                    } else d->part[y][k] += tall * (right_of(end - lo) - right_of(end - hi)) / (hi - lo);
                    if (rows) {
                        F8 t = 8 * (line - (float)k) + .5f;
                        I8 low = t < 0, high = t >= 8;
                        I8 n = __builtin_convertvector((F8)((I8)t & ~(low | high)), I8) | (high & 8);
                        I8 bits = (255 << n) & 255;
                        d->cells[y][k] ^= (uint64_t)__builtin_convertvector(bits, B8) & rows;
                    }
                }
                for (; k < w; ++k) {
                    d->part[y][k] += tall;
                    d->cells[y][k] ^= rows;
                }
            }
        }
    float sign = total < 0 ? -1 : 1;
    bool crossing = false;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            d->part[y][x] *= sign;
            float off = d->part[y][x] - (float)__builtin_popcountll(d->cells[y][x]) / 64;
            crossing |= off > .22f || off < -.22f;
        }
    if (crossing) dust_rounds(d, v, ends, contours, w, h, even);
    for (int y = 0; y < h; ++y) {
        if (top + y < 0 || top + y >= d->h) continue;
        for (int x = 0; x < w; ++x) {
            float area = d->part[y][x];
            if (area < 1e-5f || left + x < 0 || left + x >= d->w) continue;
            uint64_t cells = d->cells[y][x];
            if (!cells) {
                // The middle of the mark, as far as it lies in this pixel.
                float x0 = 1, x1 = 0, y0 = 1, y1 = 0;
                for (int i = 0; i < ends[contours - 1]; ++i) {
                    float px = v[i].x - (float)x, py = v[i].y - (float)y;
                    px = px < 0 ? 0 : px < 1 ? px : 1;
                    py = py < 0 ? 0 : py < 1 ? py : 1;
                    if (px < x0) x0 = px;
                    if (px > x1) x1 = px;
                    if (py < y0) y0 = py;
                    if (py > y1) y1 = py;
                }
                cells = UINT64_C(1) << (8 * (int)(3.999f * (y0 + y1)) + (int)(3.999f * (x0 + x1)));
            }
            grain_add(d, grain_at(d, left + x, top + y), area < 1 ? area : 1, cells);
        }
    }
}

// The corners on one side of a line x = at or y = at, and where the outline
// crosses it.
static int dust_cut(const Corner *v, int n, Corner *out, bool upright, float at, bool above)
{
    int count = 0;
    for (int i = 0; i < n; ++i) {
        Corner a = v[i], b = v[i + 1 < n ? i + 1 : 0];
        float p = (upright ? a.x : a.y) - at, q = (upright ? b.x : b.y) - at;
        if (above ? p >= 0 : p <= 0) out[count++] = a;
        if ((p < 0 && q > 0) || (p > 0 && q < 0)) {
            float t = p / (p - q);
            Corner c = {a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)};
            if (upright) c.x = at;
            else c.y = at;
            out[count++] = c;
        }
    }
    return count;
}

static inline Box dust_hull(const Vertex *v, int n)
{
    Box b = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (int i = 0; i < n; ++i) {
        Point p = v[i].p;
        if (p.x < b.x0) b.x0 = p.x;
        if (p.x > b.x1) b.x1 = p.x;
        if (p.y < b.y0) b.y0 = p.y;
        if (p.y > b.y1) b.y1 = p.y;
    }
    return b;
}

// Paint an outline whose corners count from the pixel at (left,top). The box
// tells where it lies on the page. False if it has too many corners.
static bool dust_outline(Dust *d, const Corner *shape, int *ends, int contours, double left, double top, Box box,
                         Box clip, bool even)
{
    Corner cut[4 * DUST_CORNERS], half[4 * DUST_CORNERS];
    int count = ends[contours - 1];
    if (!contains(clip, box)) {
        float side[4] = {(float)(clip.x0 - left), (float)(clip.x1 - left), (float)(clip.y0 - top),
                         (float)(clip.y1 - top)};
        int total = 0;
        for (int c = 0, i = 0; c < contours; i = ends[c++], ends[c - 1] = total) {
            int k = ends[c] - i;
            const Corner *from = shape + i;
            Corner *to = cut + total;
            for (int j = 0; j < 4; ++j) {
                // Each line at most doubles the corners.
                if (2 * k > 4 * DUST_CORNERS - total) return false;
                k = dust_cut(from, k, j & 1 ? to : half, j < 2, side[j], !(j & 1));
                from = j & 1 ? to : half;
            }
            total += k;
        }
        shape = cut;
        count = total;
        if (count < 3) return true;
        box = intersect(box, clip);
    }
    if (contours == 1 && count == 4) {
        Corner a = shape[0], b = shape[1], c = shape[2], e = shape[3];
        if ((a.x == e.x && b.x == c.x && a.y == b.y && c.y == e.y) ||
            (a.x == b.x && c.x == e.x && a.y == e.y && b.y == c.y)) {
            dust_box(d, (float)left + fminf(a.x, c.x), (float)top + fminf(a.y, c.y), (float)left + fmaxf(a.x, c.x),
                     (float)top + fmaxf(a.y, c.y));
            return true;
        }
    }
    dust_shape(d, shape, ends, contours, (int)left, (int)top, (int)ceil(box.x1 - left), (int)ceil(box.y1 - top), even);
    return true;
}

// How many chords keep within a hundredth of a pixel or so of a curve.
static inline int dust_chords(Point p, Point a, Point b, Point e, int most)
{
    double bend =
        fmax(hypot(p.x - 2 * a.x + b.x, p.y - 2 * a.y + b.y), hypot(a.x - 2 * b.x + e.x, a.y - 2 * b.y + e.y));
    int parts = (int)ceil(sqrt(48 * fmin(bend, 1e6)));
    return parts > most ? most : parts < 1 ? 1 : parts;
}

static inline Point dust_curve(Point p, Point a, Point b, Point e, double t)
{
    double u = 1 - t, p0 = u * u * u, p1 = 3 * u * u * t, p2 = 3 * u * t * t, p3 = t * t * t;
    return (Point){p0 * p.x + p1 * a.x + p2 * b.x + p3 * e.x, p0 * p.y + p1 * a.y + p2 * b.y + p3 * e.y};
}

// A whole path or one subpath, not larger than a few pixels. False if it has
// too many corners for that.
static bool dust_mark(Dust *d, const Vertex *v, int n, Matrix m, Box box, Box clip, bool even)
{
    Corner at[DUST_CORNERS + 8];
    int ends[DUST_CORNERS + 8], count = 0, contours = 0;
    if (!nonempty(intersect(box, intersect(clip, (Box){0, 0, d->w, d->h})))) return true;
    double left = floor(box.x0), top = floor(box.y0);
    if (left >= 0 && top >= 0 && left < d->w && top < d->h) {
        const Grain *g = grain_at(d, (int)left, (int)top);
        __builtin_prefetch(g, 1);
        __builtin_prefetch(g + DUST_SIDE, 1);
    }
    m.e -= left;
    m.f -= top;
    Point last = {0, 0};
    for (int i = 0; i < n; ++i) {
        Point p = map(m, v[i].p.x, v[i].p.y);
        if (count >= DUST_CORNERS) return false;
        if (v[i].verb == MOVE && count > (contours ? ends[contours - 1] : 0)) ends[contours++] = count;
        if (v[i].verb == CLOSE) {
            last = p;
            continue;
        }
        if (v[i].verb == CONTROL) {
            if (i + 2 >= n) return false;
            Point a = p, b = map(m, v[i + 1].p.x, v[i + 1].p.y), e = map(m, v[i + 2].p.x, v[i + 2].p.y);
            int parts = dust_chords(last, a, b, e, DUST_CORNERS / (n / 3 + 1) - 1);
            if (count + parts > DUST_CORNERS) return false;
            for (int j = 1; j < parts; ++j) {
                Point q = dust_curve(last, a, b, e, (double)j / parts);
                at[count++] = (Corner){(float)q.x, (float)q.y};
            }
            p = e;
            i += 2;
        }
        at[count++] = (Corner){(float)p.x, (float)p.y};
        last = p;
    }
    if (count > (contours ? ends[contours - 1] : 0)) ends[contours++] = count;
    return count < 3 || dust_outline(d, at, ends, contours, left, top, box, clip, even);
}

bool dust_tiny(Path path, Matrix m)
{
    Box b = mapped_box(m, dust_hull(path.v, path.n));
    return b.x1 - b.x0 <= DUST_SPAN - 1 && b.y1 - b.y0 <= DUST_SPAN - 1;
}

// Paint a filled path if it is a tiny mark, or if it is many of them and it is
// the same to paint them one by one. That holds if all go round the same way,
// so that where they lie on each other none can cancel another. Otherwise
// nothing is painted, and the answer is 0. It is -1 after a failure.
// A long path can come in parts. Then way keeps which way round its marks go,
// and begins as 0.
int dust_fill(Dust *d, Path path, Matrix m, Box clip, Color color, double opacity, bool even, int *way)
{
    const double most = DUST_SPAN - 1;
    Box all = mapped_box(m, dust_hull(path.v, path.n));
    if (!(all.x1 - all.x0 < 1e9 && all.y1 - all.y0 < 1e9 && fabs(all.x0) < 1e9 && fabs(all.y0) < 1e9)) return 0;
    float a = (float)opacity;
    dust_ready(d);
    d->opacity = a;
    d->ink = (F4){a * 257 * channel(color.r), a * 257 * channel(color.g), a * 257 * channel(color.b), a * 65535};
    d->apart = !way;
    d->line = 0;
    if (!way && all.x1 - all.x0 <= most && all.y1 - all.y0 <= most)
        return dust_mark(d, path.v, path.n, m, all, clip, even);
    if (even || opacity != 1) return 0;
    int sign = way ? *way : 0;
    for (int i = 0, next; i < path.n; i = next) {
        for (next = i + 1; next < path.n && path.v[next].verb != MOVE; ++next) {}
        const Vertex *v = path.v + i;
        int n = next - i;
        Box b = mapped_box(m, dust_hull(v, n));
        if (!(b.x1 - b.x0 <= most && b.y1 - b.y0 <= most) || n > DUST_CORNERS / 8) return 0;
        double turn = 0;
        for (int j = 1; j + 1 < n; ++j)
            turn += (v[j].p.x - v->p.x) * (v[j + 1].p.y - v->p.y) - (v[j].p.y - v->p.y) * (v[j + 1].p.x - v->p.x);
        int round = turn > 0 ? 1 : turn < 0 ? -1 : 0;
        if (round * sign < 0) return 0;
        if (round) sign = round;
    }
    if (way) *way = sign;
    for (int i = 0, next; i < path.n; i = next) {
        for (next = i + 1; next < path.n && path.v[next].verb != MOVE; ++next) {}
        if (!dust_mark(d, path.v + i, next - i, m, mapped_box(m, dust_hull(path.v + i, next - i)), clip, false))
            return -1;
    }
    return 1;
}

// A thin line of short pieces is a row of quadrangles, which meet where the
// line bends a little. At a corner the join is a mark of its own.
typedef struct {
    Dust *dust;
    Box clip;
    double half;  // of the width
    int join, cap;
    double miter;
    bool ok;
} Ribbon;

#define HALF_TURN 3.14159265358979323846
static void ribbon_part(Ribbon *r, const Point *p, int n)
{
    if (!r->ok) return;
    Box b = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (int i = 0; i < n; ++i) {
        if (p[i].x < b.x0) b.x0 = p[i].x;
        if (p[i].x > b.x1) b.x1 = p[i].x;
        if (p[i].y < b.y0) b.y0 = p[i].y;
        if (p[i].y > b.y1) b.y1 = p[i].y;
    }
    if (!nonempty(intersect(b, intersect(r->clip, (Box){0, 0, r->dust->w, r->dust->h})))) return;
    double left = floor(b.x0), top = floor(b.y0);
    if (b.x1 - left > DUST_SPAN || b.y1 - top > DUST_SPAN) {
        r->ok = false;
        return;
    }
    Corner c[16];
    for (int i = 0; i < n; ++i) c[i] = (Corner){(float)(p[i].x - left), (float)(p[i].y - top)};
    r->ok = dust_outline(r->dust, c, &n, 1, left, top, b, r->clip, false);
}

// The part of a round end or join from one side of the pen to another, with
// the area of a true sector.
static void ribbon_round(Ribbon *r, Point at, Point from, double angle)
{
    int n = 1 + (int)(fabs(angle) * (r->half > 1 ? 4 : 2.6));
    if (n > 13) n = 13;
    Point p[16] = {at};
    double part = angle / n, grow = r->half * sqrt(part / sin(part)), c = cos(part), s = sin(part);
    for (int i = 0; i <= n; ++i) {
        p[i + 1] = (Point){at.x + grow * from.x, at.y + grow * from.y};
        from = (Point){c * from.x - s * from.y, s * from.x + c * from.y};
    }
    ribbon_part(r, p, n + 2);
}

// The sides of a line that turns from direction a to b at a point. Without a
// real corner they are the same for both pieces.
static bool ribbon_bend(Ribbon *r, Point at, Point a, Point b, Point *side)
{
    double dot = a.x * b.x + a.y * b.y, turn = a.x * b.y - a.y * b.x;
    if (dot > .9) {
        double k = r->half / (1 + dot);
        *side = (Point){-k * (a.y + b.y), k * (a.x + b.x)};
        return true;
    }
    // The outer side is on the left if it turns to the right.
    double s = turn > 0 ? -1 : 1;
    Point p = {-s * a.y, s * a.x}, q = {-s * b.y, s * b.x};
    double h = r->half;
    if (r->join == 1) ribbon_round(r, at, p, atan2(turn, dot));
    else {
        Point v[4] = {at, {at.x + h * p.x, at.y + h * p.y}};
        int n = 2;
        // The length of a miter over the width is 1/cos of half the turn.
        if (!r->join && r->miter * r->miter * (1 + dot) >= 2 && dot > -.9999)
            v[n++] = (Point){at.x + h * (p.x + q.x) / (1 + dot), at.y + h * (p.y + q.y) / (1 + dot)};
        v[n++] = (Point){at.x + h * q.x, at.y + h * q.y};
        ribbon_part(r, v, n);
    }
    return false;
}

// The points of one subpath, with those left out that lie on a line between
// others as nearly as can be seen.
static int ribbon_points(Point *p, int n, bool closed)
{
    const double off = 1. / 64, longest = 8;
    int count = 1;
    Point anchor = p[0], last = p[0], lo = {0, 0}, hi = {0, 0};
    bool open = false;  // whether lo and hi bound the direction
    for (int i = 1; i < n; ++i) {
        Point q = {p[i].x - anchor.x, p[i].y - anchor.y};
        double len2 = q.x * q.x + q.y * q.y;
        if (!open && len2 <= off * off && (i + 1 < n || closed)) {
            last = p[i];
            continue;
        }
        bool fits = !open || (len2 > off * off && lo.x * q.y - lo.y * q.x >= 0 && q.x * hi.y - q.y * hi.x >= 0 &&
                              lo.x * q.x + lo.y * q.y > 0);
        Point back = {p[i].x - last.x, p[i].y - last.y};
        fits &= len2 <= longest * longest && back.x * q.x + back.y * q.y >= 0;
        if (!fits && (last.x != anchor.x || last.y != anchor.y)) {
            p[count++] = anchor = last;
            open = false;
            q = back;
            len2 = q.x * q.x + q.y * q.y;
        }
        if (len2 > off * off) {
            // Seen from the anchor, the point may be off to either side.
            double k = off / sqrt(len2);
            Point a = {q.x + k * q.y, q.y - k * q.x}, b = {q.x - k * q.y, q.y + k * q.x};
            if (!open || lo.x * a.y - lo.y * a.x > 0) lo = a;
            if (!open || b.x * hi.y - b.y * hi.x > 0) hi = b;
            open = true;
        }
        last = p[i];
    }
    if (last.x != anchor.x || last.y != anchor.y) p[count++] = last;
    return count;
}

// A straight piece, given by its middle and its left side at both ends.
static void ribbon_piece(Ribbon *r, Point a, Point side, Point b, Point before)
{
    double x = b.x - a.x, y = b.y - a.y, len = fabs(x) + fabs(y), from = 0, to = 1;
    int parts = 1;
    if (len > 16) {
        // Only what may be seen of a long one.
        double low[2] = {-9 - a.x, -9 - a.y}, high[2] = {r->dust->w + 9 - a.x, r->dust->h + 9 - a.y}, way[2] = {x, y};
        for (int i = 0; i < 2; ++i) {
            if (way[i]) {
                double s = low[i] / way[i], t = high[i] / way[i];
                from = fmax(from, fmin(s, t));
                to = fmin(to, fmax(s, t));
            } else if (low[i] > 0 || high[i] < 0) return;
        }
        if (from >= to) return;
        parts = (int)ceil((to - from) * len / 12);
    }
    Point u = {0, 0}, v = {0, 0};
    for (int i = 0; i <= parts; ++i) {
        double t = i == parts ? to : from + (to - from) * i / parts;
        Point o = {side.x + t * (before.x - side.x), side.y + t * (before.y - side.y)}, c = {a.x + t * x, a.y + t * y};
        Point left = {c.x + o.x, c.y + o.y}, right = {c.x - o.x, c.y - o.y};
        if (i) ribbon_part(r, (Point[]){u, left, right, v}, 4);
        u = left;
        v = right;
    }
}

static void ribbon(Ribbon *r, Point *p, int n, bool closed)
{
    if (closed && (p[n - 1].x != p[0].x || p[n - 1].y != p[0].y)) p[n++] = p[0];
    n = ribbon_points(p, n, closed);
    if (n < 2) {
        // Only a round pen leaves a mark where it does not move.
        if (r->cap == 1) {
            ribbon_round(r, p[0], (Point){1, 0}, HALF_TURN);
            ribbon_round(r, p[0], (Point){-1, 0}, HALF_TURN);
        } else if (r->cap || closed) r->ok = false;
        return;
    }
    Point dir = {0, 0}, before = {0, 0}, side = {0, 0}, ending = {0, 0};
    double h = r->half;
    for (int i = 0; i < n; ++i) {
        Point next = {0, 0};
        double len = 0;
        if (i + 1 < n) {
            next = (Point){p[i + 1].x - p[i].x, p[i + 1].y - p[i].y};
            len = hypot(next.x, next.y);
            next = (Point){next.x / len, next.y / len};
        }
        Point here;
        bool smooth = false;
        if (!i && !closed) {
            here = (Point){-h * next.y, h * next.x};
            if (r->cap == 1) ribbon_round(r, p[0], (Point){-next.y, next.x}, HALF_TURN);
            if (r->cap == 2) {
                p[0].x -= h * next.x;
                p[0].y -= h * next.y;
            }
        } else if (!i) {
            // The end of the ring is known once its last piece is.
            Point back = {p[0].x - p[n - 2].x, p[0].y - p[n - 2].y};
            double k = hypot(back.x, back.y);
            smooth = ribbon_bend(r, p[0], (Point){back.x / k, back.y / k}, next, &here);
            if (!smooth) here = (Point){-h * next.y, h * next.x};
            ending = smooth ? here : (Point){-h * back.y / k, h * back.x / k};
        } else if (i + 1 < n) {
            smooth = ribbon_bend(r, p[i], dir, next, &here);
            before = smooth ? here : (Point){-h * dir.y, h * dir.x};
            if (!smooth) here = (Point){-h * next.y, h * next.x};
        } else {
            here = before = closed ? ending : (Point){-h * dir.y, h * dir.x};
            if (!closed && r->cap == 1) ribbon_round(r, p[i], (Point){dir.y, -dir.x}, HALF_TURN);
            if (!closed && r->cap == 2) {
                p[i].x += h * dir.x;
                p[i].y += h * dir.y;
            }
        }
        if (i) ribbon_piece(r, p[i - 1], side, p[i], before);
        side = here;
        dir = next;
    }
}

// How many tiny marks a stroke is, or 0 if it is none for this painter: lines
// up to some pixels wide, with pieces that are short on the whole. Nor is one
// that lies on itself in many places, where only the union of all pieces counts.
int dust_ribbon(Path path, Matrix m, const Pen *pen)
{
    double scale = hypot(m.a, m.b), width = visible_width(pen->width, scale) * scale;
    // The pen must stay round.
    if (pen->dash || !(width > 0 && width <= 3) || fabs(hypot(m.c, m.d) - scale) > .001 * scale ||
        fabs(m.a * m.c + m.b * m.d) > .001 * scale * scale)
        return 0;
    double length = 0, part = 0, most = 0;
    int pieces = 0;
    Point lo = path.v->p, hi = lo;
    for (int i = 1; i <= path.n; ++i) {
        if (i == path.n || path.v[i].verb == MOVE) {
            // What does not move at all has its own rules.
            if (path.v[i - 1].verb != MOVE && part * scale < 1. / 32) return 0;
            length += part;
            part = 0;
            continue;
        }
        Point p = path.v[i].p;
        part += fabs(p.x - path.v[i - 1].p.x) + fabs(p.y - path.v[i - 1].p.y);
        lo = (Point){fmin(lo.x, p.x), fmin(lo.y, p.y)};
        hi = (Point){fmax(hi.x, p.x), fmax(hi.y, p.y)};
        ++pieces;
    }
    most = fmax(hi.x - lo.x, hi.y - lo.y) + pen->width;
    bool dense = pieces > 256 && 8 * length * pen->width > most * most;
    return length * scale <= 8. * pieces && !dense ? pieces : 0;
}

// Paint a stroke for which dust_ribbon() is not 0.
int dust_stroke(Dust *d, Path path, Matrix m, Box clip, const Pen *pen, Color color)
{
    dust_ready(d);
    d->opacity = 1;
    d->apart = true;
    if (!++d->lines) d->lines = 1;
    d->line = d->lines;
    d->ink = (F4){257 * channel(color.r), 257 * channel(color.g), 257 * channel(color.b), 65535};
    double scale = hypot(m.a, m.b);
    Ribbon r = {d, clip, .5 * visible_width(pen->width, scale) * scale, pen->join, pen->cap, pen->miter, true};
    for (int i = 0, next; i < path.n && r.ok; i = next) {
        for (next = i + 1; next < path.n && path.v[next].verb != MOVE; ++next) {}
        int n = 0;
        bool closed = false;
        for (int j = i; j < next; ++j) {
            const Vertex *v = path.v + j;
            Point p = map(m, v->p.x, v->p.y);
            if (!(fabs(p.x) < 1e6 && fabs(p.y) < 1e6)) return -1;
            if (n + 260 > d->room) {
                int room = 2 * d->room + 1024;
                Point *more = mem_resize(d->points, (size_t)room, sizeof *more);
                if (!more) return -1;
                d->points = more;
                d->room = room;
            }
            if (v->verb == CONTROL) {
                if (!n || j + 2 >= next) return -1;
                Point s = d->points[n - 1], b = map(m, v[1].p.x, v[1].p.y), e = map(m, v[2].p.x, v[2].p.y);
                int parts = dust_chords(s, p, b, e, 256);
                for (int k = 1; k < parts; ++k) d->points[n++] = dust_curve(s, p, b, e, (double)k / parts);
                p = e;
                j += 2;
            }
            closed = v->verb == CLOSE;
            d->points[n++] = p;
            // Whatever follows a closed part without a new beginning starts
            // where that began.
            if (closed && j + 1 < next) {
                ribbon(&r, d->points, n, true);
                d->points[0] = p;
                n = 1;
                closed = false;
            }
        }
        if (n > 1) ribbon(&r, d->points, n, closed);
    }
    return r.ok ? 1 : -1;
}

typedef struct {
    Dust *dust;
    Frame *im;
} Settling;

static bool settle_row(void *ctx, int row, int slot)
{
    (void)slot;
    Settling *s = ctx;
    Dust *d = s->dust;
    Frame *im = s->im;
    int bottom = (row + 1) * DUST_SIDE < im->h ? (row + 1) * DUST_SIDE : im->h;
    for (int i = 0; i < d->across; ++i) {
        Byte *live = d->live + (size_t)row * d->across + i;
        if (!*live) continue;
        *live = 0;
        const Grain *g = d->grain + ((size_t)row * d->across + i) * DUST_CELLS;
        int left = i * DUST_SIDE, right = left + DUST_SIDE < im->w ? left + DUST_SIDE : im->w;
        for (int y = row * DUST_SIDE; y < bottom; ++y, g += DUST_SIDE) {
            Byte *q = im->data + 3 * ((size_t)y * im->w + left);
            for (int x = 0; x < right - left; ++x, q += 3) {
                if (!g[x].ink[3]) continue;
                F4 v = __builtin_convertvector(__builtin_convertvector(g[x].ink, I4), F4) * (1.f / 257);
                float rest = 1 - v[3] * (1.f / 255);
                I4 c = __builtin_convertvector(v + (F4){q[0], q[1], q[2], 0} * rest + .5f, I4);
                q[0] = (Byte)c[0];
                q[1] = (Byte)c[1];
                q[2] = (Byte)c[2];
            }
        }
    }
    return true;
}

// Put the marks so far onto the picture, and begin with none again.
bool dust_settle(Dust *d, Pool *pool, Frame *im)
{
    Settling s = {d, im};
    dust_ready(d);
    return d->w == im->w && d->h == im->h && parallel(pool, (im->h + DUST_SIDE - 1) / DUST_SIDE, settle_row, &s);
}
