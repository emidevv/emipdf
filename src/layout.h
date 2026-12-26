// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "content.h"
#include "coverage.h"

// One layout borrows the last fully parsed vector record. Only digit
// positions inside numeric tokens can change. A miss does not move the
// input cursor. The caller should then parse that record normally.
enum { RECORD_BYTES = 768, FIELDS = 64 };
typedef struct {
    Byte low[RECORD_BYTES];
    Byte variable[RECORD_BYTES];
    int length, fields, count, repeats;
    unsigned misses;
    bool color;
    uint16_t at[FIELDS];
    signed char mask[FIELDS][16];
    Byte vertex[CELL_EDGES], lhs[FIELDS / 2], rhs[FIELDS / 2];
    bool rectangle, row;
    double ordinate[CELL_EDGES];
} Layout;

void layout_fit(Layout *l, Bytes record, const Point *points, int n, bool color);
bool layout_next(Layout *l, Lexer *s, Point *points, int *n, Color *color);
