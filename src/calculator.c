// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Calculator functions (ISO 32000-1, 7.10.5) for one point at a time.
#include "calculator.h"

Word calc_operator(Bytes name)
{
#define IS(text, op) \
    if (name.len == sizeof(text) - 1 && !memcmp(name.data, text, sizeof(text) - 1)) return op
    if (!name.len) return PS_BAD;
    switch (name.data[0]) {
    case 'a':
        IS("add", PS_ADD);
        IS("abs", PS_ABS);
        IS("and", PS_AND);
        IS("atan", PS_ATAN);
        break;
    case 'b': IS("bitshift", PS_BITSHIFT); break;
    case 'c':
        IS("copy", PS_COPY);
        IS("cvi", PS_CVI);
        IS("cvr", PS_CVR);
        IS("cos", PS_COS);
        IS("ceiling", PS_CEILING);
        break;
    case 'd':
        IS("dup", PS_DUP);
        IS("div", PS_DIV);
        break;
    case 'e':
        IS("exch", PS_EXCH);
        IS("eq", PS_EQ);
        IS("exp", PS_EXP);
        break;
    case 'f':
        IS("false", PS_FALSE);
        IS("floor", PS_FLOOR);
        break;
    case 'g':
        IS("ge", PS_GE);
        IS("gt", PS_GT);
        break;
    case 'i':
        IS("index", PS_INDEX);
        IS("idiv", PS_IDIV);
        break;
    case 'l':
        IS("lt", PS_LT);
        IS("le", PS_LE);
        IS("ln", PS_LN);
        IS("log", PS_LOG);
        break;
    case 'm':
        IS("mul", PS_MUL);
        IS("mod", PS_MOD);
        break;
    case 'n':
        IS("neg", PS_NEG);
        IS("not", PS_NOT);
        IS("ne", PS_NE);
        break;
    case 'o': IS("or", PS_OR); break;
    case 'p': IS("pop", PS_POP); break;
    case 'r':
        IS("roll", PS_ROLL);
        IS("round", PS_ROUND);
        break;
    case 's':
        IS("sub", PS_SUB);
        IS("sin", PS_SIN);
        IS("sqrt", PS_SQRT);
        break;
    case 't':
        IS("true", PS_TRUE);
        IS("truncate", PS_TRUNCATE);
        break;
    case 'x': IS("xor", PS_XOR); break;
    }
    return PS_BAD;
#undef IS
}

static bool put(Buffer *steps, Word op, double num)
{
    enum { MAX_STEPS = 1 << 21 };
    Step s = {.op = (uint8_t)op, .num = num};
    return append(steps, &s, sizeof s, MAX_STEPS * sizeof s);
}

static int here(const Buffer *steps) { return (int)(steps->len / sizeof(Step)); }

static void aim(Buffer *steps, int from) { ((Step *)(void *)steps->data)[from].to = here(steps); }

static bool block(Buffer *steps, Lexer *s, int depth)
{
    enum { NESTING = 48 };
    if (depth > NESTING) return false;
    for (;;) {
        Obj v = token(s);
        if (v.kind == RPROC) return true;
        if (v.kind == PROC) {
            int test = here(steps);
            if (!put(steps, PS_UNLESS, 0) || !block(steps, s, depth + 1)) return false;
            Obj next = token(s);
            if (next.kind == PROC) {
                int leave = here(steps);
                if (!put(steps, PS_JUMP, 0)) return false;
                aim(steps, test);
                if (!block(steps, s, depth + 1) || !word(token(s), "ifelse")) return false;
                aim(steps, leave);
            } else if (word(next, "if")) aim(steps, test);
            else return false;
            continue;
        }
        Word op = v.kind == NUMBER ? PS_NUMBER : v.kind == KEYWORD ? calc_operator(v.raw) : PS_BAD;
        if (op == PS_BAD || !put(steps, op, op == PS_NUMBER ? v.num : 0)) return false;
    }
}

bool calc_parse(Buffer *steps, Bytes text)
{
    Lexer s = lexer(text);
    return token(&s).kind == PROC && block(steps, &s, 0);
}

static void crossing(Probe *p, double gap, double slope)
{
    if (!slope || p->n == p->cap) return;
    double step = -gap / slope;
    if (fabs(step) <= p->reach) p->hit[p->n++] = p->at + step;
}

// All whole numbers within reach, or the next ones if they are too many.
static void levels(Probe *p, double x, double slope)
{
    double far = p->reach * fabs(slope), low = ceil(x - far), high = floor(x + far);
    if (!(high - low < p->cap - p->n)) {
        low = floor(x);
        high = low + 1;
    }
    for (int i = 0; i <= high - low; ++i) crossing(p, x - (low + i), slope);
}

static void turn(void *base, size_t size, int count, int by)
{
    Byte tmp[CALC_STACK * sizeof(double)], *p = base;
    size_t head = (size_t)by * size, rest = (size_t)(count - by) * size;
    memcpy(tmp, p + rest, head);
    memmove(p + head, p, rest);
    memcpy(p, tmp, head);
}

// One pass over the steps. Without a probe the compiler removes all of the
// derivatives.
static inline __attribute__((always_inline)) bool calculate(const Step *code, int from, int to, const double *in,
                                                            int m, double *out, int results, Probe *probe)
{
    double s[CALC_STACK], d[CALC_STACK];
    bool truth[CALC_STACK];
    int n = m;
    for (int i = 0; i < n; ++i) {
        s[i] = in[i];
        truth[i] = false;
        if (probe) d[i] = 1;
    }
#define NEED(k)                    \
    do {                           \
        if (n < (k)) return false; \
    } while (0)
#define ROOM(k)                                 \
    do {                                        \
        if (n > CALC_STACK - (k)) return false; \
    } while (0)
#define ONE(value, rate)                  \
    do {                                  \
        NEED(1);                          \
        double x = s[n - 1];              \
        if (probe) { d[n - 1] = (rate); } \
        s[n - 1] = (value);               \
        truth[n - 1] = false;             \
    } while (0)
#define TWO(value, rate)                     \
    do {                                     \
        NEED(2);                             \
        --n;                                 \
        double x = s[n - 1], y = s[n];       \
        if (probe) {                         \
            double dx = d[n - 1], dy = d[n]; \
            (void)dx;                        \
            (void)dy;                        \
            d[n - 1] = (rate);               \
        }                                    \
        s[n - 1] = (value);                  \
        truth[n - 1] = false;                \
    } while (0)
#define TEST(relation)                               \
    do {                                             \
        NEED(2);                                     \
        --n;                                         \
        double x = s[n - 1], y = s[n];               \
        bool alike = truth[n - 1] == truth[n];       \
        (void)alike;                                 \
        if (probe) {                                 \
            crossing(probe, x - y, d[n - 1] - d[n]); \
            d[n - 1] = 0;                            \
        }                                            \
        s[n - 1] = (relation);                       \
        truth[n - 1] = true;                         \
    } while (0)
#define LOGIC(sign)                                                                                 \
    do {                                                                                            \
        NEED(2);                                                                                    \
        --n;                                                                                        \
        double x = s[n - 1], y = s[n];                                                              \
        truth[n - 1] = truth[n - 1] && truth[n];                                                    \
        s[n - 1] = truth[n - 1] ? (x != 0)sign(y != 0) : calc_signed(calc_bits(x) sign calc_bits(y)); \
        if (probe) d[n - 1] = 0;                                                                    \
    } while (0)
#define SWAP(type, v)            \
    do {                         \
        type t = (v)[n - 1];     \
        (v)[n - 1] = (v)[n - 2]; \
        (v)[n - 2] = t;          \
    } while (0)
    for (const Step *p = code + from, *end = code + to; p < end; ++p) {
        switch ((Word)p->op) {
        case PS_NUMBER:
        case PS_TRUE:
        case PS_FALSE:
            ROOM(1);
            s[n] = p->op == PS_NUMBER ? p->num : p->op == PS_TRUE;
            truth[n] = p->op != PS_NUMBER;
            if (probe) d[n] = 0;
            ++n;
            break;
        case PS_UNLESS:
            NEED(1);
            if (!s[--n]) p = code + p->to - 1;
            break;
        case PS_JUMP: p = code + p->to - 1; break;
        case PS_ABS:
            if (probe && n) crossing(probe, s[n - 1], d[n - 1]);
            ONE(fabs(x), x < 0 ? -d[n - 1] : d[n - 1]);
            break;
        case PS_ADD: TWO(x + y, dx + dy); break;
        case PS_SUB: TWO(x - y, dx - dy); break;
        case PS_MUL: TWO(x * y, x * dy + y * dx); break;
        case PS_DIV: TWO(x / y, (dx * y - x * dy) / (y * y)); break;
        case PS_EXP: TWO(calc_power(x, y), y * pow(x, y - 1) * dx + (dy ? log(x) * pow(x, y) * dy : 0)); break;
        case PS_ATAN:
            // The result starts again at zero on the positive axis.
            if (probe && n > 1) crossing(probe, s[n - 2], d[n - 2]);
            TWO(calc_atan(x, y), (dx * y - x * dy) / ((x * x + y * y) * CALC_DEGREE));
            break;
        case PS_IDIV: TWO(calc_divide(x, y), 0); break;
        case PS_MOD: TWO(calc_modulo(x, y), 0); break;
        case PS_BITSHIFT: TWO(calc_shift(x, y), 0); break;
        case PS_NEG: ONE(-x, -d[n - 1]); break;
        case PS_SQRT: ONE(sqrt(x), d[n - 1] / (2 * sqrt(x))); break;
        case PS_SIN: ONE(calc_sine(x, false), calc_sine(x, true) * CALC_DEGREE * d[n - 1]); break;
        case PS_COS: ONE(calc_sine(x, true), -calc_sine(x, false) * CALC_DEGREE * d[n - 1]); break;
        case PS_LN: ONE(calc_log(x), d[n - 1] / x); break;
        case PS_LOG: ONE(log10(x), d[n - 1] / (x * 2.302585092994046)); break;
        case PS_CVR: NEED(1); break;
        case PS_FLOOR:
        case PS_CEILING:
        case PS_TRUNCATE:
        case PS_CVI:
        case PS_ROUND:
            if (probe && n) levels(probe, p->op == PS_ROUND ? s[n - 1] + .5 : s[n - 1], d[n - 1]);
            switch ((Word)p->op) {
            case PS_FLOOR: ONE(floor(x), 0); break;
            case PS_CEILING: ONE(ceil(x), 0); break;
            case PS_ROUND: ONE(calc_round(x), 0); break;
            case PS_CVI: ONE(calc_whole(x), 0); break;
            default: ONE(trunc(x), 0);
            }
            break;
        case PS_EQ: TEST(alike && x == y); break;
        case PS_NE: TEST(!alike || x != y); break;
        case PS_LT: TEST(calc_less(x, y)); break;
        case PS_LE: TEST(x <= y); break;
        case PS_GT: TEST(calc_less(y, x)); break;
        case PS_GE: TEST(x >= y); break;
        case PS_AND: LOGIC(&); break;
        case PS_OR: LOGIC(|); break;
        case PS_XOR: LOGIC(^); break;
        case PS_NOT:
            NEED(1);
            s[n - 1] = truth[n - 1] ? !s[n - 1] : calc_signed(~calc_bits(s[n - 1]));
            if (probe) d[n - 1] = 0;
            break;
        case PS_POP:
            NEED(1);
            --n;
            break;
        case PS_DUP:
            NEED(1);
            ROOM(1);
            s[n] = s[n - 1];
            truth[n] = truth[n - 1];
            if (probe) d[n] = d[n - 1];
            ++n;
            break;
        case PS_EXCH:
            NEED(2);
            SWAP(double, s);
            SWAP(bool, truth);
            if (probe) SWAP(double, d);
            break;
        case PS_INDEX:
            NEED(1);
            {
                int k = calc_integer(s[n - 1]);
                if (k < 0 || k > n - 2) return false;
                k = n - 2 - k;
                s[n - 1] = s[k];
                truth[n - 1] = truth[k];
                if (probe) d[n - 1] = d[k];
            }
            break;
        case PS_COPY:
            NEED(1);
            {
                int k = calc_integer(s[--n]);
                if (k < 0 || k > n) return false;
                ROOM(k);
                memcpy(s + n, s + n - k, (size_t)k * sizeof *s);
                memcpy(truth + n, truth + n - k, (size_t)k * sizeof *truth);
                if (probe) memcpy(d + n, d + n - k, (size_t)k * sizeof *d);
                n += k;
            }
            break;
        case PS_ROLL:
            NEED(2);
            {
                int j = calc_integer(s[n - 1]), k = calc_integer(s[n - 2]);
                n -= 2;
                if (k < 0 || k > n) return false;
                if (k < 2 || !(j = (j % k + k) % k)) break;
                turn(s + n - k, sizeof *s, k, j);
                turn(truth + n - k, sizeof *truth, k, j);
                if (probe) turn(d + n - k, sizeof *d, k, j);
            }
            break;
        case PS_BAD:
        case PS_WORDS: return false;
        }
    }
#undef NEED
#undef ROOM
#undef ONE
#undef TWO
#undef TEST
#undef LOGIC
#undef SWAP
    if (n < results) return false;
    memcpy(out, s + n - results, (size_t)results * sizeof *out);
    return true;
}

bool calc_run(const Step *code, int from, int to, const double *in, int m, double *out, int n)
{ return calculate(code, from, to, in, m, out, n, NULL); }

bool calc_probe(const Step *code, int steps, double in, double *out, int n, Probe *p)
{ return calculate(code, 0, steps, &in, 1, out, n, p); }
