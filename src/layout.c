// SPDX-License-Identifier: AGPL-3.0-or-later
#include "layout.h"
#include "decimal.h"
#include <string.h>

// Learn the byte layout of one fully parsed color/path record. Replaying a
// layout requires the same punctuation and exactly the same widths of digit
// runs. Every repeated point, including cubic controls and closing vertices,
// must continue to equal the retained vertex to which it was bound.
static bool train(Layout *l, const Byte *from, const Byte *end, const Point *points, int count, bool color)
{
    size_t n = (size_t)(end - from);
    if (n < 32 || n > RECORD_BYTES || memchr(from, '%', n)) return false;
    l->fields = l->repeats = 0;
    memset(l->variable, 0, n);
    Lexer s = {from, end};
    double values[FIELDS];
    while (s.p < end) {
        Obj v = token(&s);
        if (v.kind == INVALID || v.kind == END) return false;
        if (v.kind != NUMBER) continue;
        int i = l->fields++;
        const Byte *p = v.raw.data;
        if (i == FIELDS || v.raw.len > 16 || !digit(*p)) return false;
        unsigned a = 0;
        while (a < v.raw.len && digit(p[a])) ++a;
        unsigned b = a == v.raw.len ? 0 : (unsigned)v.raw.len - a - 1;
        if (!a || a > 7 || b > 8) return false;
        values[i] = v.num;
        l->at[i] = (uint16_t)(p - from);
#ifdef VECTOR_DECIMALS
        memcpy(l->mask[i], selectors[a][b], 16);
#endif
        for (size_t j = 0; j < v.raw.len; ++j) l->variable[p - from + j] = digit(p[j]) ? 9 : 0;
    }
    int start = color ? 3 : 0;
    if (l->fields < start + 4 || (l->fields - start) % 2) return false;
#ifdef VECTOR_DECIMALS
    if (l->fields % 2) {
        l->at[l->fields] = l->at[0];
        memcpy(l->mask[l->fields], l->mask[0], 16);
    }
#endif
    l->color = color;
    l->rectangle = l->fields == start + 4;
    if (l->rectangle && count != 4) return false;
    l->count = count;
    if (!l->rectangle) {
        memset(l->vertex, 255, sizeof l->vertex);
        for (int k = start; k < l->fields; k += 2) {
            Point q = {values[k], values[k + 1]};
            int first = -1;
            for (int j = 0; j < count; ++j)
                if (q.x == points[j].x && q.y == points[j].y) {
                    if (l->vertex[j] == 255) l->vertex[j] = (Byte)k;
                    first = l->vertex[j];
                }
            if (first < 0) return false;
            if (first != k) {
                l->lhs[l->repeats] = (Byte)first;
                l->rhs[l->repeats++] = (Byte)k;
            }
        }
        for (int j = 0; j < count; ++j)
            if (l->vertex[j] == 255) return false;
    }
    // A row of contours often shares all its ordinates. When each
    // coordinate pair directly supplies a distinct vertex, require
    // those y tokens (including every digit) to match literally.
    // A change forces a full parse. If the very next record fails,
    // let both coordinates vary again while training that record.
    l->row = !color && !l->rectangle && l->fields == 2 * count && l->misses == 1;
    if (l->row) {
        for (int i = 0; i < count; ++i)
            if (l->vertex[i] != 2 * i) l->row = false;
        if (l->row)
            for (int i = 0; i < count; ++i) {
                int k = 2 * i + 1;
                l->ordinate[i] = values[k];
                size_t end_field = k + 1 < l->fields ? l->at[k + 1] : n;
                memset(l->variable + l->at[k], 0, end_field - l->at[k]);
            }
    }
    for (size_t j = 0; j < n; ++j) l->low[j] = l->variable[j] ? '0' : from[j];
    l->length = (int)n;
    return true;
}

void layout_fit(Layout *l, Bytes record, const Point *points, int n, bool color)
{
    // Do not repeatedly train on irregular records.
    if (l->misses++ >= 4 && (l->misses & 15)) return;
    if (!record.len || n < 3 || n > CELL_EDGES || !train(l, record.data, record.data + record.len, points, n, color))
        l->length = 0;
}

bool layout_next(Layout *l, Lexer *s, Point *points, int *n, Color *color)
{
    const Byte *p = s->p;
    // A replay always needs at least two coordinate pairs, in addition
    // to the optional RGB triplet. Keep this invariant local to the reader.
    if (l->length < 32 || l->length > RECORD_BYTES || l->fields < (color ? 7 : 4) || l->fields > FIELDS ||
        !!color != l->color || s->end - p < l->length + 16 || !delim(p[l->length]) ||
        !match_ranges(p, l->low, l->variable, l->length))
        return false;
    double v[FIELDS];
#ifdef VECTOR_DECIMALS
    if (l->row) {
        for (int i = 0; i < l->count; i += 2) {
            int a = 2 * i, b = i + 1 < l->count ? a + 2 : a;
            double x[2];
            aligned_pair(x, p + l->at[a], p + l->at[b], l->mask[a], l->mask[b]);
            points[i] = (Point){x[0], l->ordinate[i]};
            if (i + 1 < l->count) points[i + 1] = (Point){x[1], l->ordinate[i + 1]};
        }
        *n = l->count;
        s->p += l->length;
        l->misses = 0;
        return true;
    }
    for (int i = 0; i < l->fields; i += 2)
        aligned_pair(v + i, p + l->at[i], p + l->at[i + 1], l->mask[i], l->mask[i + 1]);
#else
    for (int i = 0; i < l->fields; ++i) {
        Lexer at = {p + l->at[i], p + l->length};
        if (!quick_number(&at, v + i)) return false;
    }
#endif
    if (color) {
        if (v[0] > 1 || v[1] > 1 || v[2] > 1) return false;
        *color = (Color){v[0], v[1], v[2]};
    }
    if (l->rectangle) {
        int i = color ? 3 : 0;
        double x = v[i], y = v[i + 1], u = x + v[i + 2], z = y + v[i + 3];
        points[0] = (Point){x, y};
        points[1] = (Point){u, y};
        points[2] = (Point){u, z};
        points[3] = (Point){x, z};
        *n = 4;
    } else {
        for (int j = 0; j < l->repeats; ++j) {
            int a = l->lhs[j], b = l->rhs[j];
            if (v[a] != v[b] || v[a + 1] != v[b + 1]) return false;
        }
        for (int j = 0; j < l->count; ++j) {
            int k = l->vertex[j];
            points[j] = (Point){v[k], v[k + 1]};
        }
        *n = l->count;
    }
    s->p += l->length;
    l->misses = 0;
    return true;
}
