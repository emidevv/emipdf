// SPDX-License-Identifier: AGPL-3.0-or-later
#include "type3.h"

// Only d1 glyphs inherit the caller's fill color. Require agreement
// between the glyph metrics and the widths array before caching the path.
static bool contour(Lexer *s, Builder *b, double width, Box *bounds)
{
    double a[6];
    int n = 0;
    bool metrics = false;
    for (unsigned i = 0; i < 65536; ++i) {
        Obj v = token(s);
        if (v.kind == NUMBER) {
            if (n == 6 || fabs(v.num) > 1e9) return false;
            a[n++] = v.num;
            continue;
        }
        if (!metrics) {
            if (n != 6 || !word(v, "d1") || fabs(width - a[0]) > 1e-8 || a[1] || a[2] > a[4] || a[3] > a[5])
                return false;
            *bounds = (Box){a[2], a[3], a[4], a[5]};
            metrics = true;
        } else if (n == 2 && (word(v, "m") || word(v, "l"))) {
            if (!vertex(b, word(v, "m") ? MOVE : LINE, a[0], a[1])) return false;
        } else if (n == 4 && word(v, "re")) {
            if (!rectangle(b, a[0], a[1], a[2], a[3])) return false;
        } else if (n == 6 && word(v, "c")) {
            if (!cubic(b, (Point){a[0], a[1]}, (Point){a[2], a[3]}, (Point){a[4], a[5]})) return false;
        } else if (n == 4 && b->n && (word(v, "v") || word(v, "y"))) {
            Point first = {a[0], a[1]}, last = {a[2], a[3]};
            if (word(v, "v") ? !cubic(b, b->v[b->n - 1].p, first, last) : !cubic(b, first, last, last)) return false;
        } else if (!n && word(v, "h")) {
            if (!close_path(b)) return false;
        } else if (!n && (word(v, "f") || word(v, "F"))) {
            return b->n && token(s).kind == END;
        } else return !n && !b->n && v.kind == END;
        n = 0;
    }
    return false;
}

bool type3_outline(Bytes program, Matrix m, double width, Arena *arena, Glyph *glyph)
{
    if (!matrix_ok(m) || m.b || m.a <= 0 || !m.d || !(width >= 0 && width * m.a <= 1024)) return false;
    Lexer s = lexer(program);
    Box bounds = {0};
    Builder b = {0};
    bool ok = contour(&s, &b, width, &bounds);
    for (int i = 0; ok && i < b.n; ++i) {
        Point p = b.v[i].p;
        if (p.x < bounds.x0 || p.y < bounds.y0 || p.x > bounds.x1 || p.y > bounds.y1) ok = false;
        p = map(m, p.x, p.y);
        if (!(fabs(p.x) < 1e6 && fabs(p.y) < 1e6)) ok = false;
        b.v[i].p = p;
    }
    Glyph result = {.advance = width * m.a};
    if (ok) ok = freeze(&b, arena, &result.path);
    if (ok) *glyph = result;
    clear_path(&b);
    return ok;
}
