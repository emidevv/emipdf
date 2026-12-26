// SPDX-License-Identifier: AGPL-3.0-or-later
// Parse PDF functions into immutable programs and evaluate batches of inputs.
#include "func.h"
#include <string.h>
#include <limits.h>
#include <stdio.h>
#include <float.h>

// func.h has one or two inputs and RGB as output. In here a function has up
// to this many of each: m input columns, and count rows of n doubles.
#define CHANNELS 32

// A symbolic operand stack turns copy, roll and index into references.
// Conditional arms with equal stack effects merge via per-lane selects.
// Dynamic stack operations check indices and widths before use.
#define STACK_LIMIT 128
#define MAX_EXPR (1 << 21)
#define MAX_REGS 192
#define NO_BOUND UINT32_MAX

typedef enum {
    INPUT,
    NUM,
    ADD,
    SUB,
    MUL,
    DIV,
    NEG,
    ABS,
    SQRT,
    SIN,
    COS,
    FLOOR,
    CEIL,
    TRUNC,
    ROUND,
    EQ,
    NE,
    LT,
    LE,
    GT,
    GE,
    NOT,
    CHOOSE,
    TO_REAL,
    TO_UINT,
    UADD,
    UMUL,
    UXOR,
    UAND,
    UOR,
    UADDC,
    UMULC,
    UXORC,
    UANDC,
    UORC,
    USHL,
    USHR,
    UREM,
    ADDC,
    SUBC,
    MULC,
    DIVC,
    LN,
    LOG10,
    POWER,
    ATAN,
    IDIV,
    REM,
    BAND,
    BOR,
    BXOR,
    IAND,
    IOR,
    IXOR,
    INOT,
    SHIFT,
    REPEAT,
    UCHOOSE,
    UDIV,
    DUP,
    EXCH,
    POP,
    COPY,
    ROLL,
    INDEX,
    TRUE_,
    FALSE_,
    BAD,
    JFALSE,
    JUMP,
    CVI,
    SCALED_MUL,
    UMUL_ADD,
    UMULC_ADD,
    UADD_MASK,
    UXOR_MASK,
    UADD_REM,
    UXOR_REM,
    UREM32,
    UADD_REM32,
    UADD_CONST_MASK,
    UOR_LSL,
    UOR_LSR,
    UXOR_LSL,
    UXOR_LSR,
    UAND_LSL,
    UAND_LSR,
    UADD_LSL,
    UADD_LSR,
    UREDUCE,
    UADD_REDUCE,
    SCALED_RESIDUE,
    BIASED_RESIDUE,
    LINEAR,
    SCALE_SUM,
    PRODUCT_SUM,
    DOUBLE_SCALE,
    PRODUCT4,
    ABS_PRODUCT,
    MASK_SUM,
    FUNNEL,
    XOR_LEFT,
    XOR_RIGHT,
    CHAIN
} Code;

// Graph positions fit in 23 bits even for three component streams.
// The factor of a fused multiply-add replaces its range after lowering:
// both are bounded PDF integers, distinct from the real-value sentinel.
_Static_assert(MAX_EXPR * 3 <= (1 << 23) && CHAIN < 256, "expression fields");
typedef struct {
    unsigned op : 8, slot : 23, boolean : 1;
    int a, b, c;
    double num;
    union {
        uint32_t upper, factor;
    };
    int last;
} Expr;

static inline Expr expression(Code op, int a, int b, int c, double num, uint32_t upper, bool boolean)
{ return (Expr){.op = op, .a = a, .b = b, .c = c, .num = num, .upper = upper, .boolean = boolean}; }

typedef struct {
    double lo, hi;
} Interval;
enum { PROOF_SLOTS = 128 };
typedef struct {
    int budget, key[PROOF_SLOTS];
    Interval span[PROOF_SLOTS];
} Bounds;

typedef struct Memo Memo;
typedef struct {
    Memo *memo;
    Bounds proof;
    int base;
    bool external;
    Expr *e;
    int n, cap, limit, guard;
    int inputs, prefix, next;
    int literals[33];
    bool dynamic, ordered;
    const double *domain;
} Compiler;
typedef struct {
    int v[STACK_LIMIT], n;
} Stack;
typedef struct Chain Chain;
typedef struct Loop Loop;
typedef struct Step Step;
typedef struct {
    uint8_t op, d, a, b, c, guarded, shift, consumed;
    union {
        double num;
        struct {
            uint32_t value, reciprocal;
        } u;
        Loop *loop;
        Chain *chain;
    } imm;
} Instruction;
struct Function {
    Instruction *code;
    int inputs, outputs, count, length, regs, out[CHANNELS];
    double domain[2 * CHANNELS], range[2 * CHANNELS];
    Loop *loops;
    Chain *chains;
    int scratch, programs;
    int cut, key;
    bool wide;
    Step *dynamic;
    enum { TAPE, DYNAMIC, SAMPLED, EXPONENTIAL, STITCHING, COMPONENTS } kind;
    struct Function **children;
    int pieces;
    double *bounds, *encode;
    double power, c0[CHANNELS], c1[CHANNELS];
    Buffer samples;
    int bits, order, size[CHANNELS];
    double decode[2 * CHANNELS];
};
typedef union {
    double f[FUNC_LANES];
    uint32_t u[FUNC_LANES];
} Vector;
struct Registers {
    _Alignas(32) Vector data;
};

static bool same_expression(const Expr *x, const Expr *y)
{
    return x->op == y->op && x->a == y->a && x->b == y->b && x->c == y->c && x->boolean == y->boolean &&
           x->upper == y->upper && !memcmp(&x->num, &y->num, sizeof(double));
}

static bool grow_graph(Compiler *c, int add)
{
    if (add > c->limit - c->n) return false;
    int n = c->cap ? c->cap * 2 : 256;
    if (n < c->n + add) n = c->n + add;
    if (n > c->limit) n = c->limit;
    Expr *e = mem_resize(c->e, (size_t)n, sizeof *e);
    if (!e) return false;
    c->e = e;
    c->cap = n;
    return true;
}

static int node(Compiler *c, Expr v)
{
    // Integer operators can fault for data in an unselected arm. Keep
    // the arm predicate alive through the last such operator.
    if (v.op == CVI || v.op == IDIV || v.op == REM || (v.op >= IAND && v.op <= SHIFT)) v.c = c->guard;
    // A branch test and its body often need the same squares or
    // transcendental functions. Search a small live window so reuse
    // doesn't arbitrarily extend a register's lifetime.
    if ((v.op == MUL && v.a == v.b) || v.op == SIN || v.op == COS || v.op == SQRT || (v.op >= LN && v.op <= ATAN)) {
        // A reusable block may not consult the preceding CSE
        // window. Its moving inputs are all newly formed selects.
        if (v.a < c->base) c->external = true;
        int pos = c->next < c->prefix ? c->next : c->n;
        for (int j = pos - 1; j > v.a && j >= pos - 24; --j)
            if (same_expression(c->e + j, &v)) return j;
    }
#ifndef EMIPDF_NO_FUNCTION_PREFIX
    // Separate component functions often share a calculation and differ
    // only in the projection at the end. Share the common expression
    // sequence while opcodes, dependencies, literals and types all agree.
    // Once they diverge, emit each remainder independently.
    if (c->next < c->prefix) {
        if (same_expression(c->e + c->next, &v)) return c->next++;
        c->prefix = 0;
    }
#endif
    if (c->n == c->cap && !grow_graph(c, 1)) return -1;
    int id = c->n++;
    c->e[id] = v;
    return id;
}

static int scalar(Compiler *c, double num, bool boolean)
{
    // The small integers used for stack shuffles dominate long programs.
    // Share their nodes even when they are eliminated before scheduling.
    int *cached = NULL;
    if (!boolean && num >= -16 && num <= 16 && num == trunc(num) && (num != 0 || !signbit(num))) {
        cached = c->literals + ((int)num + 16);
        if (*cached) return *cached;
    }
    int id = node(c, expression(NUM, -1, -1, -1, num, NO_BOUND, boolean));
    if (cached) {
        *cached = id;
        c->external = true;
    }
    return id;
}

static int real(Compiler *c, int id)
{
    if (id < 0 || c->e[id].upper == NO_BOUND) return id;
    return node(c, expression(TO_REAL, id, -1, -1, 0, NO_BOUND, false));
}

// Bound the input of cvi through monotone arithmetic. The domain
// already clips the inputs. Evaluate the same rounded operations on
// endpoints, and abandon the proof on overflow or a large dependency
// graph. A failed proof leaves the checked per-lane conversion intact.
static bool limits(const Compiler *c, int id, Interval *out, Bounds *proof)
{
    // Repeated stack references can form a diamond at every select.
    // Reuse bounds only for the identical, unchanged expression node.
    unsigned slot = (unsigned)id % PROOF_SLOTS;
    if (proof->key[slot] == id + 1) {
        *out = proof->span[slot];
        return true;
    }
    if (--proof->budget < 0) return false;
    const Expr *v = c->e + id;
    Interval a, b;
    if (v->upper != NO_BOUND) {
        *out = (Interval){0, v->upper};
        return true;
    }
    if (v->op == INPUT) {
        *out = (Interval){c->domain[2 * id], c->domain[2 * id + 1]};
        return true;
    }
    if (v->op == NUM) {
        *out = (Interval){v->num, v->num};
        return isfinite(v->num);
    }
    if (v->a < 0 || !limits(c, v->a, &a, proof)) return false;
    switch (v->op) {
    case TO_REAL: *out = a; break;
    case NEG: *out = (Interval){-a.hi, -a.lo}; break;
    case ABS: *out = (Interval){0, fmax(fabs(a.lo), fabs(a.hi))}; break;
    case FLOOR: *out = (Interval){floor(a.lo), floor(a.hi)}; break;
    case CEIL: *out = (Interval){ceil(a.lo), ceil(a.hi)}; break;
    case SQRT:
        if (a.lo < 0) return false;
        *out = (Interval){sqrt(a.lo), sqrt(a.hi)};
        break;
    case TRUNC: *out = (Interval){trunc(a.lo), trunc(a.hi)}; break;
    case ADDC: *out = (Interval){a.lo + v->num, a.hi + v->num}; break;
    case MULC:
    case DIVC: {
        if (v->op == DIVC && !v->num) return false;
        double x = v->op == MULC ? a.lo * v->num : a.lo / v->num;
        double y = v->op == MULC ? a.hi * v->num : a.hi / v->num;
        *out = v->num < 0 ? (Interval){y, x} : (Interval){x, y};
        break;
    }
    case IDIV:
    case REM: {
        // The checked evaluator requires a nonzero integer divisor
        // on active lanes and writes zero elsewhere. Neither result
        // can exceed the dividend in magnitude. A remainder keeps
        // the sign of the dividend.
        double lo = fmin(a.lo, 0), hi = fmax(a.hi, 0);
        if (v->op == REM) *out = (Interval){lo, hi};
        else {
            if (!limits(c, v->b, &b, proof)) return false;
            if (b.lo >= 0) *out = (Interval){lo, hi};
            else if (b.hi <= 0) *out = (Interval){-hi, -lo};
            else *out = (Interval){fmin(lo, -hi), fmax(hi, -lo)};
        }
        break;
    }
    case ADD:
    case SUB:
    case CHOOSE:
    case MUL:
        if (v->a == v->b) b = a;
        else if (!limits(c, v->b, &b, proof)) return false;
        if (v->op == ADD) *out = (Interval){a.lo + b.lo, a.hi + b.hi};
        else if (v->op == SUB) *out = (Interval){a.lo - b.hi, a.hi - b.lo};
        else if (v->op == CHOOSE) *out = (Interval){fmin(a.lo, b.lo), fmax(a.hi, b.hi)};
        else if (v->a == v->b) {
            double r = fmax(fabs(a.lo), fabs(a.hi));
            *out = (Interval){0, r * r};
        } else {
            // A bilinear map reaches both extrema at corners.
            double p = a.lo * b.lo, q = a.lo * b.hi, r = a.hi * b.lo, t = a.hi * b.hi;
            *out = (Interval){fmin(fmin(p, q), fmin(r, t)), fmax(fmax(p, q), fmax(r, t))};
        }
        break;
    default: return false;
    }
    if (!isfinite(out->lo) || !isfinite(out->hi)) return false;
    proof->key[slot] = id + 1;
    proof->span[slot] = *out;
    return true;
}

static int unary(Compiler *c, Code op, int a)
{
    if (a < 0) return -1;
    Expr x = c->e[a];
    if (op == NOT && !x.boolean) op = INOT;
    if ((op == NOT) != x.boolean) return -1;
    if (op == NEG && x.op == NEG) return x.a;
    if (op == NEG && x.op == SUB) return node(c, expression(SUB, x.b, x.a, -1, 0, NO_BOUND, false));
    if (op == NOT && x.op >= EQ && x.op <= GE) {
        static const Code opposite[] = {NE, EQ, GE, GT, LE, LT};
        x.op = opposite[x.op - EQ];
        return node(c, x);
    }
    if (op == TO_UINT) {
        if (x.upper != NO_BOUND) return a;
        int i = x.op == FLOOR ? x.a : a;
        Interval span;
        // The graph is append-only until scheduling except when the
        // repeated-block compiler rewrites nodes. In that case do
        // not use any bounds left by a previous conversion.
        c->proof.budget = 64;
        if (c->memo) memset(c->proof.key, 0, sizeof c->proof.key);
        if (limits(c, i, &span, &c->proof) && span.lo >= 0 && span.hi <= INT32_MAX)
            return node(c, expression(op, i, -1, -1, 0, (uint32_t)span.hi, false));
        // Check the truncation and signed range on the active lanes.
        op = CVI;
    }
    a = real(c, a);
    if (a < 0) return -1;
    return node(c, expression(op, a, -1, -1, 0, NO_BOUND, op == NOT));
}

static uint32_t bit_bound(uint32_t x)
{
    x |= x >> 1;
    x |= x >> 2;
    x |= x >> 4;
    x |= x >> 8;
    return x | (x >> 16);
}

// Group the offset with the product in a proved nonnegative
// integer sum, independent of the order of addition. Build fresh
// nodes so an observer of either partial sum still sees its value.
static bool product(const Expr *v) { return v->op == UMULC || (v->op == UMUL && v->a == v->b); }

static int biased_sum(Compiler *c, int base, int term, double bias, uint32_t limit)
{
    uint32_t bound = c->e[term].upper + (uint32_t)bias;
    int id = node(c, expression(UADDC, term, -1, -1, bias, bound, false));
    return id < 0 ? -1 : node(c, expression(UADD, base, id, -1, bound, limit, false));
}

static int binary(Compiler *c, Code op, int a, int b)
{
    if (a < 0 || b < 0) return -1;
    Expr x = c->e[a], y = c->e[b];
    if (x.boolean || y.boolean) {
        if (!x.boolean || !y.boolean) return op == EQ || op == NE ? scalar(c, op == NE, true) : -1;
        switch (op) {
        case UAND: op = BAND; break;
        case UOR: op = BOR; break;
        case UXOR: op = BXOR; break;
        case EQ:
        case NE: break;
        default: return -1;
        }
        return node(c, expression(op, a, b, -1, 0, NO_BOUND, true));
    }
    // A negated addend and subtraction have the same IEEE operation,
    // including the sign of a cancellation. Expose both spellings.
    if (op == ADD && (x.op == NEG || y.op == NEG)) {
        int p = x.op == NEG ? b : a, q = x.op == NEG ? x.a : y.a;
        p = real(c, p);
        if (p < 0) return -1;
        return node(c, expression(SUB, p, q, -1, 0, NO_BOUND, false));
    }
    if (op == POWER && y.op == NUM && y.num == 2) return binary(c, MUL, a, a);
    if ((op == UREM || op == IDIV) && y.op == NUM && !y.num && c->guard < 0) return -1;
    // Canonicalize operand order, including reversed comparisons. Repeated
    // calculations can use different stack shuffles to supply the operands.
    bool swap = x.op == NUM || (y.op != NUM && a > b);
    if (swap && (op == MUL || op == ADD || op == UAND || op == UXOR || op == UOR || (op >= EQ && op <= GE))) {
        static const Code reversed[] = {EQ, NE, GT, GE, LT, LE};
        if (op >= EQ && op <= GE) op = reversed[op - EQ];
        int temp = a;
        a = b;
        b = temp;
        Expr v = x;
        x = y;
        y = v;
    }
    bool constant = y.op == NUM;
    if (constant && op >= LT && op <= GE) c->ordered = true;
    uint32_t right = y.upper;
    if (constant && y.num >= 0 && y.num <= INT32_MAX && y.num == trunc(y.num)) right = (uint32_t)y.num;
    if (x.upper != NO_BOUND && right != NO_BOUND) {
        // A reduction inside a sum modulo the same number is
        // redundant if the expanded sum also fits in a word. Only
        // unwrap products, leaving earlier state updates in place.
        if (op == UREM && constant && right && x.op == UADD) {
            for (int j = 0; j < 2; ++j) {
                int base = j ? x.b : x.a;
                Expr t = c->e[j ? x.a : x.b];
                if ((t.op != UREM && t.op != UREM32 && t.op != UREDUCE) || t.num != right) continue;
                Expr term = c->e[t.a];
                if (term.op != UMULC_ADD && term.op != UMULC && !(term.op == UADDC && product(c->e + term.a))) continue;
                uint64_t bound = (uint64_t)c->e[base].upper + term.upper;
                if (bound >= NO_BOUND) continue;
                a = node(c, expression(UADD, base, t.a, -1, term.upper, (uint32_t)bound, false));
                if (a < 0) return -1;
                x = c->e[a];
                break;
            }
        }
        // Conservative nonnegative range propagation is sufficient to lower
        // exact integer arithmetic into native SIMD-friendly uint32_t loops.
        uint64_t limit = NO_BOUND;
        Code fast = op;
        switch (op) {
        case ADD:
            fast = constant ? UADDC : UADD;
            limit = (uint64_t)x.upper + right;
            break;
        case MUL:
            fast = constant ? UMULC : UMUL;
            limit = (uint64_t)x.upper * right;
            break;
        case UAND:
            fast = constant ? UANDC : UAND;
            limit = x.upper < right ? x.upper : right;
            break;
        case UOR:
        case UXOR:
            if (constant) fast = op == UOR ? UORC : UXORC;
            limit = bit_bound(x.upper | right);
            break;
        case IDIV:
            if (!constant || !right || x.upper > INT32_MAX) break;
            if (right == 1) return a;
            limit = x.upper / right;
            if (!(right & (right - 1))) {
                int shift = 0;
                for (uint32_t t = right; t > 1; t >>= 1) ++shift;
                right = (uint32_t)shift;
                fast = USHR;
            } else fast = UDIV;
            break;
        case UREM:
            if (!constant || !right) break;
            limit = right - 1;
            if (!(right & (right - 1))) {
                fast = UANDC;
                --right;
            } else if (x.upper < right) return a;
            else if (x.upper < (uint64_t)right * 2) fast = UREDUCE;
            else if (x.upper > INT32_MAX) fast = UREM32;
            break;
        default: break;
        }
        if (op == ADD && limit < NO_BOUND) {
            if (constant && x.op == UADD) {
                if (product(c->e + x.b)) return biased_sum(c, x.a, x.b, y.num, (uint32_t)limit);
                if (product(c->e + x.a)) return biased_sum(c, x.b, x.a, y.num, (uint32_t)limit);
            } else if (x.op == UADDC && product(&y)) return biased_sum(c, x.a, b, x.num, (uint32_t)limit);
            else if (y.op == UADDC && product(&x)) return biased_sum(c, y.a, a, y.num, (uint32_t)limit);
        }
        // Add and multiply may exceed the signed word before a
        // reduction. Keep a proved nonnegative result in a full word
        // until it is consumed, reserving UINT32_MAX as the sentinel.
        if (limit <= INT32_MAX || (limit < NO_BOUND && (op == ADD || op == MUL)))
            return node(c, expression(fast, a, constant ? -1 : b, -1, (double)right, (uint32_t)limit, false));
    }
    switch (op) {
    case UREM: op = REM; break;
    case UAND: op = IAND; break;
    case UOR: op = IOR; break;
    case UXOR: op = IXOR; break;
    default: break;
    }
    a = real(c, a);
    b = real(c, b);
    if (a < 0 || b < 0) return -1;
    if (constant && op == SUB) {
        op = ADD;
        y.num = -y.num;
    }
    if (constant && op >= ADD && op <= DIV)
        return node(c, expression(ADDC + (op - ADD), a, -1, -1, y.num, NO_BOUND, false));
    return node(c, expression(op, a, b, -1, 0, NO_BOUND, op >= EQ && op <= GE));
}

static bool push(Stack *s, int v)
{
    if (s->n >= STACK_LIMIT || v < 0) return false;
    s->v[s->n++] = v;
    return true;
}

static int pop(Stack *s) { return s->n ? s->v[--s->n] : -1; }

static bool constant_int(Compiler *c, Stack *s, int *out)
{
    int a = pop(s);
    if (a < 0) return false;
    Expr x = c->e[a];
    if (x.op != NUM) {
        c->dynamic = true;
        return false;
    }
    if (x.boolean || x.num < INT32_MIN || x.num > INT32_MAX || x.num != trunc(x.num)) return false;
    *out = (int)x.num;
    return true;
}

static int choose(Compiler *c, int test, int a, int b)
{
    if (a < 0 || b < 0 || test < 0) return -1;
    if (a == b) return a;
    if (c->e[a].boolean != c->e[b].boolean) {
        c->dynamic = true;
        return -1;
    }
    uint32_t u = c->e[a].upper, v = c->e[b].upper;
    if (u != NO_BOUND && v != NO_BOUND) return node(c, expression(UCHOOSE, a, b, test, 0, u > v ? u : v, false));
    a = real(c, a);
    b = real(c, b);
    if (a < 0 || b < 0) return -1;
    return node(c, expression(CHOOSE, a, b, test, 0, NO_BOUND, c->e[a].boolean));
}

static bool merge_stack(Compiler *c, Stack *out, int test, const Stack *yes, const Stack *no)
{
    if (yes->n != no->n) return false;
    out->n = yes->n;
    for (int j = 0; j < out->n; ++j) {
        int id = choose(c, test, yes->v[j], no->v[j]);
        if (id < 0) return false;
        out->v[j] = id;
    }
    return true;
}

// A bounded index can select a source with no lane-dependent address.
// Otherwise let the checked stack interpreter validate the active values.
static bool indexed(Compiler *c, Stack *s)
{
    int id = pop(s);
    if (id < 0) return false;
    uint32_t limit = c->e[id].upper;
    if (limit >= (unsigned)s->n || limit > 32) {
        c->dynamic = true;
        return false;
    }
    int result = s->v[s->n - 1];
    for (int j = 1; j <= (int)limit; ++j) {
        int test = binary(c, EQ, id, scalar(c, j, false));
        result = choose(c, test, s->v[s->n - 1 - j], result);
        if (result < 0) return false;
    }
    return push(s, result);
}

// A literal shift is a permutation of references. For a variable
// shift normalize the signed remainder, then rotate by each selected
// power of two using lane-wise selects.
static bool rotate_fixed(Compiler *c, int *p, int n, int shift)
{
    if (n < 2) return true;
    if (c->e[shift].op == NUM) {
        int j = ((int)c->e[shift].num % n + n) % n;
        int tmp[STACK_LIMIT];
        memcpy(tmp, p, (size_t)n * sizeof(int));
        for (int i = 0; i < n; ++i) p[(i + j) % n] = tmp[i];
        return true;
    }
    if (n > 32) {
        c->dynamic = true;
        return false;
    }
    int width = scalar(c, n, false);
    // Reduce an integer offset separately when the underlying count
    // is unsigned. This also handles negative shifts without signed
    // remainder or conversion of a negative value to a word.
    Expr offset = c->e[shift];
    if (offset.op == ADDC && c->e[offset.a].op == TO_REAL && fabs(offset.num) <= INT32_MAX &&
        offset.num == trunc(offset.num)) {
        int k = ((int)offset.num % n + n) % n;
        shift = c->e[offset.a].a;
        if (k) shift = binary(c, ADD, shift, scalar(c, k, false));
        if (shift < 0) return false;
    }
    bool nonnegative = c->e[shift].upper != NO_BOUND;
    int r = binary(c, UREM, shift, width);
    if (!nonnegative) r = binary(c, UREM, binary(c, ADD, r, width), width);
    if (r < 0) return false;
    for (int j = 1; j < n; j *= 2) {
        int bit = binary(c, UAND, r, scalar(c, j, false));
        int test = binary(c, NE, bit, scalar(c, 0, false));
        int tmp[32];
        for (int i = 0; i < n; ++i) {
            tmp[i] = choose(c, test, p[(i + n - j) % n], p[i]);
            if (tmp[i] < 0) return false;
        }
        memcpy(p, tmp, n * sizeof(int));
    }
    return true;
}

static bool rotated(Compiler *c, Stack *s)
{
    int shift = pop(s);
    if (shift < 0 || !s->n || c->e[shift].boolean) return false;
    Expr j = c->e[shift];
    if (j.op == NUM && (j.num < INT32_MIN || j.num > INT32_MAX || j.num != trunc(j.num))) return false;
    int width = s->v[s->n - 1];
    if (c->e[width].op == NUM) {
        int n;
        if (!constant_int(c, s, &n) || n < 0 || n > s->n) return false;
        return rotate_fixed(c, s->v + s->n - n, n, shift);
    }

    // A computed width changes only the top part of the stack. Bound
    // the number of alternative permutations, and require every one
    // to fit. Zero and one leave all slots unchanged.
    --s->n;
    enum { WIDTHS = 8 };
    uint32_t limit = c->e[width].upper;
    if (limit > WIDTHS || limit > (unsigned)s->n) {
        c->dynamic = true;
        return false;
    }
    int original[WIDTHS], tmp[WIDTHS], *end = s->v + s->n;
    memcpy(original, end - limit, limit * sizeof(int));
    for (int n = 2; n <= (int)limit; ++n) {
        memcpy(tmp, original + limit - n, n * sizeof(int));
        if (!rotate_fixed(c, tmp, n, shift)) return false;
        int test = binary(c, EQ, width, scalar(c, n, false));
        for (int i = 0; i < n; ++i) {
            int v = choose(c, test, tmp[i], end[i - n]);
            if (v < 0) return false;
            end[i - n] = v;
        }
    }
    return true;
}

static bool compile_block(Compiler *c, Lexer *lex, Stack *s, int depth);

static bool conditional(Compiler *c, Lexer *lex, Stack *s, int depth)
{
    int test = pop(s);
    if (test < 0 || !c->e[test].boolean) return false;
    Stack yes = *s, no = *s;
    int guard = c->guard;
    c->guard = guard < 0 ? test : binary(c, UAND, guard, test);
    if (c->guard < 0 || !compile_block(c, lex, &yes, depth + 1)) return false;
    Obj next = token(lex);
    if (next.kind == PROC) {
        int inv = unary(c, NOT, test);
        c->guard = guard < 0 ? inv : binary(c, UAND, guard, inv);
        if (c->guard < 0 || !compile_block(c, lex, &no, depth + 1) || !word(token(lex), "ifelse")) return false;
    } else if (!word(next, "if")) return false;
    c->guard = guard;
    if (c->e[test].op == NUM) {
        *s = c->e[test].num ? yes : no;
        return true;
    }
    if (yes.n != no.n) {
        // Only another branch or a data-dependent copy can reconcile
        // different heights. A fixed suffix cannot fix this underflow.
        Lexer suffix = *lex;
        Obj t;
        while ((t = token(&suffix)).kind > INVALID)
            if (t.kind == PROC || word(t, "copy")) {
                c->dynamic = true;
                break;
            }
        return false;
    }
    return merge_stack(c, s, test, &yes, &no);
}

// Lookup by leading letter, comparing the entire keyword in each case.
static Code lookup(Obj v)
{
#define KEY(s, code) \
    if (v.raw.len == sizeof(s) - 1 && !memcmp(v.raw.data, s, sizeof(s) - 1)) return code
    if (v.kind != KEYWORD || !v.raw.len) return BAD;
    switch (v.raw.data[0]) {
    case 'a':
        KEY("add", ADD);
        KEY("abs", ABS);
        KEY("and", UAND);
        KEY("atan", ATAN);
        break;
    case 'b': KEY("bitshift", SHIFT); break;
    case 'c':
        KEY("copy", COPY);
        KEY("cvi", TO_UINT);
        KEY("cvr", TO_REAL);
        KEY("cos", COS);
        KEY("ceiling", CEIL);
        break;
    case 'd':
        KEY("dup", DUP);
        KEY("div", DIV);
        break;
    case 'e':
        KEY("exch", EXCH);
        KEY("eq", EQ);
        KEY("exp", POWER);
        break;
    case 'f':
        KEY("false", FALSE_);
        KEY("floor", FLOOR);
        break;
    case 'g':
        KEY("ge", GE);
        KEY("gt", GT);
        break;
    case 'i':
        KEY("index", INDEX);
        KEY("idiv", IDIV);
        break;
    case 'l':
        KEY("lt", LT);
        KEY("le", LE);
        KEY("ln", LN);
        KEY("log", LOG10);
        break;
    case 'm':
        KEY("mul", MUL);
        KEY("mod", UREM);
        break;
    case 'n':
        KEY("neg", NEG);
        KEY("not", NOT);
        KEY("ne", NE);
        break;
    case 'o': KEY("or", UOR); break;
    case 'p': KEY("pop", POP); break;
    case 'r':
        KEY("roll", ROLL);
        KEY("round", ROUND);
        break;
    case 's':
        KEY("sub", SUB);
        KEY("sin", SIN);
        KEY("sqrt", SQRT);
        break;
    case 't':
        KEY("true", TRUE_);
        KEY("truncate", TRUNC);
        break;
    case 'x': KEY("xor", UXOR); break;
    }
    return BAD;
#undef KEY
}

static bool one_operand(Code op)
{ return (op >= NEG && op <= ROUND) || op == LN || op == LOG10 || op == NOT || op == TO_UINT || op == TO_REAL; }

typedef enum { REAL_VALUE, INT_VALUE, BOOL_VALUE } Type;
typedef struct {
    double n;
    Type type;
} Value;

static bool apply(Code op, Value a, Value b, Value *out);
static bool integer(double x);

static Value literal(const Expr *v)
{ return (Value){v->num, v->boolean ? BOOL_VALUE : integer(v->num) ? INT_VALUE : REAL_VALUE}; }

static bool operator_(Compiler *c, Stack *s, Code op)
{
    if (op == BAD) return false;
    if (op == DUP) return s->n && push(s, s->v[s->n - 1]);
    if (op == EXCH) {
        if (s->n < 2) return false;
        int tmp = s->v[s->n - 1];
        s->v[s->n - 1] = s->v[s->n - 2];
        s->v[s->n - 2] = tmp;
        return true;
    }
    if (op == POP) return pop(s) >= 0;
    if (op == INDEX) {
        if (s->n && c->e[s->v[s->n - 1]].op != NUM) return indexed(c, s);
        int i;
        return constant_int(c, s, &i) && i >= 0 && i < s->n && push(s, s->v[s->n - 1 - i]);
    }
    if (op == COPY) {
        int n;
        if (!constant_int(c, s, &n) || n < 0 || n > s->n || n > STACK_LIMIT - s->n) return false;
        memcpy(s->v + s->n, s->v + s->n - n, (size_t)n * sizeof(int));
        s->n += n;
        return true;
    }
    if (op == ROLL) return rotated(c, s);
    if (op == TRUE_ || op == FALSE_) return push(s, scalar(c, op == TRUE_, true));
    // Folding stack arithmetic here also keeps computed constant roll,
    // copy and index operands in the static register schedule.
    int arity = one_operand(op) ? 1 : 2;
    if (s->n >= arity) {
        const Expr *b = c->e + s->v[s->n - 1], *a = c->e + s->v[s->n - arity];
        Value value;
        if (a->op == NUM && b->op == NUM && apply(op, literal(a), literal(b), &value)) {
            s->n -= arity;
            return push(s, scalar(c, value.n, value.type == BOOL_VALUE));
        }
    }
    if (op == SHIFT) {
        int value = pop(s), src = pop(s);
        if (src < 0 || value < 0 || c->e[src].boolean || c->e[value].boolean) return false;
        Expr amount = c->e[value];
        if (amount.op == NUM && amount.num == trunc(amount.num) && fabs(amount.num) <= 31 &&
            c->e[src].upper != NO_BOUND) {
            int shift = (int)amount.num;
            uint64_t base = c->e[src].upper;
            uint64_t bound = shift < 0 ? base >> -shift : base << shift;
            if (bound <= INT32_MAX)
                return push(
                    s, node(c, expression(shift < 0 ? USHR : USHL, src, -1, -1, abs(shift), (uint32_t)bound, false)));
        }
        return push(s, binary(c, SHIFT, src, value));
    }
    int b = pop(s);
    if (b < 0) return false;
    if (op == TO_REAL) return !c->e[b].boolean && push(s, real(c, b));
    int id = one_operand(op) ? unary(c, op, b) : binary(c, op, pop(s), b);
    return push(s, id);
}

// Cache short sequences of top-level guarded assignments within a
// single program. A new copy must have identical bytes (including
// internal token boundaries). The stack can change only by translating
// a trailing group of selects. Earlier values must be the same graph
// nodes. A select's type and bound, but never its operands, are
// consulted when compiling a use of it.
enum { BLOCK_STACK = 24, BLOCK_CACHE = 128 };
typedef struct {
    Bytes text;
    int first, count, base, n;
    int in[BLOCK_STACK], out[BLOCK_STACK];
} Phrase;

// A provisional omission is committed only after the live-graph loop
// verifier maps its original copy and insertion point to the same loop.
typedef struct {
    int at, first, count, states, copies;
} Gap;
struct Memo {
    Phrase pending, item[BLOCK_CACHE];
    Gap gap[512];
    int used, gaps, omitted, extra;
    size_t budget;
    bool verified;
};

static inline int translated(int x, int base, int offset) { return x >= base ? x + offset : x; }

static bool compatible(const Compiler *c, const Stack *s, const Phrase *p)
{
    int offset = c->n - p->first;
    for (int j = p->base + offset; j < c->n; ++j)
        if (c->e[j].op != CHOOSE) return false;
    for (int i = 0; i < p->n; ++i) {
        int id = p->in[i];
        if (s->v[i] != translated(id, p->base, offset)) return false;
        if (id >= p->base) {
            const Expr *a = c->e + id, *b = c->e + s->v[i];
            if (a->op != b->op || a->upper != b->upper || a->boolean != b->boolean) return false;
        }
    }
    return true;
}

static bool replay(Compiler *c, Stack *s, const Phrase *p)
{
    int offset = c->n - p->first;
    if (p->count > c->cap - c->n && !grow_graph(c, p->count)) return false;
    for (int i = 0; i < p->count; ++i) {
        Expr e = c->e[p->first + i];
        e.a = translated(e.a, p->base, offset);
        e.b = translated(e.b, p->base, offset);
        e.c = translated(e.c, p->base, offset);
        c->e[c->n + i] = e;
    }
    c->n += p->count;
    for (int i = 0; i < p->n; ++i) s->v[i] = translated(p->out[i], p->base, offset);
    return true;
}

// Check that a copy preserves every stack slot under translation,
// including every select and its type. Thus the same compatibility
// checks remain valid across a run without materializing its interior.
static bool recurrent(const Compiler *c, const Phrase *p)
{
    if (p->count < 12) return false;
    unsigned seen = 0;
    for (int j = 0; j < p->n; ++j) {
        int id = p->in[j], tail = p->out[j];
        if (tail != translated(id, p->base, p->count)) return false;
        if (id < p->base) continue;
        seen |= 1u << (id - p->base);
        const Expr *a = c->e + id, *b = c->e + tail;
        if (a->op != b->op || a->upper != b->upper || a->boolean != b->boolean) return false;
    }
    return seen == (1u << (p->first - p->base)) - 1;
}

static bool omit(Compiler *c, const Phrase *p)
{
    Memo *m = c->memo;
    if (p->count > c->limit - c->n - m->omitted) return false;
    int j = m->gaps;
    while (j && m->gap[j - 1].at == c->n && m->gap[j - 1].first != p->first) --j;
    if (j && m->gap[j - 1].at == c->n) ++m->gap[j - 1].copies;
    else {
        if (m->gaps == (int)(sizeof m->gap / sizeof *m->gap)) return false;
        m->gap[m->gaps++] = (Gap){c->n, p->first, p->count, p->first - p->base, 1};
    }
    m->omitted += p->count;
    return true;
}

static bool checkpoint(Compiler *c, Stack *s, Lexer *lex)
{
    Memo *m = c->memo;
    Phrase *p = &m->pending;
    if (!m->budget || c->n <= c->inputs + 1 || c->e[c->n - 1].op != CHOOSE || c->e[c->n - 2].op != CHOOSE) return true;
    if (p->text.data && !c->external && s->n == p->n && c->n > p->first && c->n - p->first <= 128 &&
        lex->p - p->text.data <= 4096) {
        p->text.len = (size_t)(lex->p - p->text.data);
        p->count = c->n - p->first;
        memcpy(p->out, s->v, (size_t)s->n * sizeof(int));
        m->item[m->used++ % BLOCK_CACHE] = *p;
    }
    p->text.data = NULL;
    if (s->n > BLOCK_STACK) return true;
    const Phrase *last[2];
    int held = 0, hits = 0;
    for (;;) {
        spaces(lex);
        const Byte *a = lex->p;
        const Phrase *match = NULL;
        for (int i = 0; i < m->used && i < BLOCK_CACHE; ++i) {
            const Phrase *q = m->item + i;
            size_t len = q->text.len;
            if (q->n != s->n || len >= (size_t)(lex->end - a) || !delim(a[len])) continue;
            if (m->budget < len) {
                m->budget = 0;
                break;
            }
            m->budget -= len;
            if (!memcmp(q->text.data, a, len) && compatible(c, s, q)) {
                match = q;
                break;
            }
        }
        if (!match) break;
        // Keep enough full copies for discovery and at least the last
        // 24 graph nodes for subsequent common-expression lookups.
        if (++hits > 32 && recurrent(c, match)) {
            if (held == 2) {
                if (!omit(c, last[0])) break;
                last[0] = last[1];
                --held;
            }
            last[held++] = match;
        } else {
            if (held) break;
            if (!replay(c, s, match)) return false;
        }
        lex->p += match->text.len;
    }
    for (int j = 0; j < held; ++j)
        if (!compatible(c, s, last[j]) || !replay(c, s, last[j])) return false;
    p->text.data = lex->p;
    p->n = s->n;
    memcpy(p->in, s->v, (size_t)s->n * sizeof(int));
    p->base = p->first = c->n;
    while (p->base > c->inputs && c->n - p->base < BLOCK_STACK && c->e[p->base - 1].op == CHOOSE) --p->base;
    c->base = p->base;
    c->external = false;
    return true;
}

// A freshly pushed, non-interned literal has no other users. If
// the very next operator stored its value as an immediate, reclaim
// the literal now, before the graph grows to thousands of such pairs.
// This does not cross a conditional, component or cached block.
static void consume_literal(Compiler *c, Stack *s, int pos)
{
    if (pos < 0 || c->n != pos + 2 || !s->n || s->v[s->n - 1] != pos + 1) return;
    Expr v = c->e[pos + 1];
    if (v.upper == NO_BOUND || v.a < 0 || v.a >= pos || v.b >= 0 || v.c >= 0) return;
    // When the preceding operand was also the last graph node,
    // a stack reference is the only possible remaining observer.
    // Fuse the same pairs as the backward liveness pass in place.
    if (v.a == pos - 1 && s->n <= 8) {
        bool unique = true;
        for (int i = 0; i < s->n - 1; ++i) unique &= s->v[i] != v.a;
        const Expr *u = c->e + v.a;
        Code combined = BAD;
        if (v.op == UADDC && u->op == UMUL) combined = UMUL_ADD;
        if (v.op == UADDC && u->op == UMULC && u->num < (1u << 23)) combined = UMULC_ADD;
        if (v.op == UREM && u->op == UADD) combined = UADD_REM;
        if (v.op == UANDC && u->op == UADD) combined = UADD_MASK;
        if (v.op == UANDC && u->op == UXOR) combined = UXOR_MASK;
        if (unique && combined != BAD) {
            v.op = combined;
            v.a = u->a;
            v.b = u->b;
            // No register is assigned yet. Temporarily retain the
            // multiply constant until the range analysis is complete.
            if (combined == UMULC_ADD) v.slot = (unsigned)u->num;
            --pos;
            --c->n;
        }
    }
    c->e[pos] = v;
    --c->n;
    s->v[s->n - 1] = pos;
}

static bool compile_block(Compiler *c, Lexer *lex, Stack *s, int depth)
{
    if (depth > 48) return false;
    int fresh = -1;
    for (;;) {
        // The calculator grammar contains only short keywords,
        // numbers and braces. Leave uncommon numeric spellings to the
        // regular lexer and require a delimiter after each token.
        spaces(lex);
        const Byte *p = lex->p, *end = lex->end;
        if (p == end) return false;
        Byte ch = *p;
        int previous = fresh;
        fresh = -1;
        if ((unsigned)(ch - 'a') < 26) {
            const Byte *q = p + 1;
            while (q != end && ((unsigned)(*q - 'a') < 26 || digit(*q))) ++q;
            if (q != end && !delim(*q)) return false;
            lex->p = q;
            Obj v = {.kind = KEYWORD, .raw = {p, (size_t)(q - p)}};
            if (!operator_(c, s, lookup(v))) return false;
            if (previous >= 0) consume_literal(c, s, previous);
        } else if (ch == '}') {
            ++lex->p;
            return true;
        } else if (ch == '{') {
            ++lex->p;
            if (!conditional(c, lex, s, depth)) return false;
            if (!depth && c->memo && !checkpoint(c, s, lex)) return false;
        } else {
            double value;
            if (digit(ch) && p + 1 < end && white(p[1])) {
                value = ch - '0';
                lex->p += 2;
            } else {
                Obj v = token(lex);
                if (v.kind != NUMBER) return false;
                value = v.num;
            }
            int pos = c->n;
            if (!push(s, scalar(c, value, false))) return false;
            if (!depth && c->memo && !c->base && value > 16 && c->n == pos + 1) fresh = pos;
        }
    }
}

// Look for translations of a block in the live expression graph. Each
// incoming edge must either keep referring to one invariant expression or
// pick up the same output of the previous copy. Verify every edge in every
// copy, and require that no other value is live at a block boundary.
#define PERIOD 48
#define PARAMS 12
#define STRIDE 12
typedef struct {
    int from, to, result;  // initial expression, final expression, offset in body
    bool counter;
} Parameter;

struct Loop {
    Loop *next;
    int pc, size, steps, width, n;
    Parameter arg[PARAMS];
    bool predicate_only, feeds;
    unsigned char suffix;
    Instruction body[2 * PERIOD], passes[2 * PERIOD];
};

static bool same_op(const Expr *x, const Expr *y)
{ return x->op == y->op && x->boolean == y->boolean && !memcmp(&x->num, &y->num, sizeof(double)); }

static int argument(Loop *l, const Expr *e, int start, int x, int y)
{
    if (x < 0) return y < 0 ? 0 : -1;
    if (y < 0 || e[x].upper != NO_BOUND || e[y].upper != NO_BOUND) return -1;
    int pos = e[x].slot - start, next = e[y].slot - start;
    if (pos >= 0) return next == pos + l->width ? PARAMS + pos : -1;
    if (x == y) next = -1;
    else if (next < 0 || next >= l->width) return -1;
    for (int k = 0; k < l->n; ++k) {
        Parameter *a = l->arg + k;
        if (a->from == x) return a->result == next ? k : -1;
        if (next >= 0 && a->result == next) return -1;
    }
    if (l->n == PARAMS) return -1;
    l->arg[l->n] = (Parameter){.from = x, .result = next};
    return l->n++;
}

static bool edge(const Loop *l, int reg, int id, const int *base)
{
    if (reg >= PARAMS) return id == base[reg - PARAMS];
    const Parameter *a = l->arg + reg;
    return id == (a->result < 0 ? a->from : base[a->result - l->width]);
}

// An isolated integer accumulator does not influence any other value.
// Its increment over a period can be accumulated separately. Permit an
// optional select between adding the constant and retaining the old value.
static bool counter(const Loop *l, int k)
{
    int update = l->arg[k].result;
    const Instruction *out = l->body + update;
    bool gated = out->op == CHOOSE;
    int add = update;
    if (gated) {
        if (out->a == k) add = out->b - PARAMS;
        else if (out->b == k) add = out->a - PARAMS;
        else return false;
        if (add < 0 || out->c == k || out->c == add + PARAMS) return false;
    }
    const Instruction *op = l->body + add;
    double step = op->imm.num;
    if (op->op != ADDC || op->a != k || step < 0 || step > (0x1p53 - INT32_MAX) / (MAX_EXPR * 3) || step != trunc(step))
        return false;
    for (int i = 0; i < l->width; ++i) {
        if (i == update || i == add) continue;
        const Instruction *s = l->body + i;
        int src[] = {s->a, s->b, s->c};
        for (int j = 0; j < 3; ++j)
            if (src[j] == k || src[j] == PARAMS + add) return false;
    }
    for (int i = 0; i < l->n; ++i)
        if (i != k && l->arg[i].result == add) return false;
    return true;
}

// Some loops export a counter and a final predicate, but no one
// observes the terminal coordinates. Prove this on the live graph:
// the suffix must recompute the very same predicate, and no changing
// input or intermediate may have a later use other than the counters.
static bool predicate_only(Loop *l, const Expr *e, const int *first, int available)
{
    int g = -1;
    for (int j = 0; j < l->n; ++j) {
        const Parameter *p = l->arg + j;
        if (p->result < 0) continue;
        const Instruction *s = l->body + p->result;
        if (s->op != CHOOSE || s->c < PARAMS || (g >= 0 && g != s->c - PARAMS)) return false;
        g = s->c - PARAMS;
    }
    if (g < 0 || g >= l->width || g >= available - l->size) return false;
    const int *suffix = first + l->size;
    int end = suffix[g];
    for (int j = 0; j < l->n; ++j) {
        const Parameter *p = l->arg + j;
        if (p->result >= 0 && !p->counter && e[p->to].last > end) return false;
    }
    for (int i = 0; i <= g; ++i) {
        const Expr *x = e + first[i], *y = e + suffix[i];
        const Instruction *s = l->body + i;
        if (!same_op(x, y) || y->upper != NO_BOUND || (i < g && y->last > end) ||
            !(x->a < 0 ? y->a < 0 : edge(l, s->a, y->a, suffix)) ||
            !(x->b < 0 ? y->b < 0 : edge(l, s->b, y->b, suffix)) ||
            !(x->c < 0 ? y->c < 0 : edge(l, s->c, y->c, suffix)))
            return false;
    }
    l->suffix = (unsigned char)(g + 1);
    return true;
}

static bool repeated(Loop *l, Expr *e, const int *ids, int start, int n, int p, int *budget)
{
    const int *first = ids + start;
    l->width = p;
    l->n = 0;
    for (int j = 0; j < p; ++j) {
        if (--*budget < 0) return false;
        Expr *x = e + first[j], *y = e + first[p + j];
        if (!same_op(x, y) || x->upper != NO_BOUND || y->upper != NO_BOUND || x->op == TO_REAL || x->op == INPUT)
            return false;
        int a = argument(l, e, start, x->a, y->a);
        int b = argument(l, e, start, x->b, y->b);
        int c = argument(l, e, start, x->c, y->c);
        if (a < 0 || b < 0 || c < 0) return false;
        // A sentinel for unused operands keeps the counter-use test exact.
        l->body[j] = (Instruction){.op = x->op,
                                   .d = PARAMS + j,
                                   .guarded = x->c >= 0,
                                   .a = x->a < 0 ? 255 : a,
                                   .b = x->b < 0 ? 255 : b,
                                   .c = x->c < 0 ? 255 : c,
                                   .imm.num = x->num};
    }
    int steps = 2;
    for (; steps < (n - start) / p; ++steps) {
        const int *base = first + steps * p;
        bool ok = true;
        for (int j = 0; j < p; ++j) {
            if (--*budget < 0) return false;
            Expr *x = e + base[j];
            Instruction s = l->body[j];
            if (!same_op(e + first[j], x) || x->upper != NO_BOUND ||
                !(s.a == 255 ? x->a < 0 : edge(l, s.a, x->a, base)) ||
                !(s.b == 255 ? x->b < 0 : edge(l, s.b, x->b, base)) ||
                !(s.c == 255 ? x->c < 0 : edge(l, s.c, x->c, base))) {
                ok = false;
                break;
            }
        }
        if (!ok) break;
    }
    if (steps < 2 * STRIDE) return false;

    // Alternate the two sets of state registers so the next iteration
    // starts in place, without a vector copy or an aliased destination.
    uint8_t alt[256];
    for (int j = 0; j < 256; ++j) alt[j] = (uint8_t)j;
    for (int j = 0; j < l->n; ++j) {
        Parameter *a = l->arg + j;
        if (a->result < 0) continue;
        a->counter = counter(l, j);
        alt[j] = PARAMS + a->result;
        alt[PARAMS + a->result] = j;
    }
    for (int j = 0; j < p; ++j) {
        Instruction s = l->body[j];
        s.d = alt[s.d];
        s.a = alt[s.a];
        s.b = alt[s.b];
        s.c = alt[s.c];
        l->body[p + j] = s;
    }
    for (int j = 0; j < 2 * p; ++j) {
        Instruction *s = l->body + j;
        if (s->a == 255) s->a = 0;
        if (s->b == 255) s->b = 0;
        if (s->c == 255) s->c = 0;
    }

    // A copy may export only state variables. Each must still be
    // live at the exit, so their destination slots cannot overlap.
    // Keep an exceptional tail on the tape if it needs more or fewer
    // results. The evaluator accepts any number of full copies.
    l->pc = start;
    int j = 0;
    for (; j < steps * p; ++j) {
        int end = (j / p + 1) * p;
        bool state = alt[PARAMS + j % p] < PARAMS;
        int last = e[first[j]].last;
        if (state && end == steps * p) {
            if (last <= first[end - 1]) break;
        } else if (last > first[end + (state ? p : 0) - 1]) break;
    }
    l->steps = j / p;
    if (l->steps < STRIDE) return false;
    l->size = l->steps * p;
    for (int i = 0; i < l->n; ++i) {
        Parameter *a = l->arg + i;
        if (a->result >= 0) a->to = first[l->size - p + a->result];
    }
    l->predicate_only = predicate_only(l, e, first, n - start);
    return true;
}

static int live_index(const int *ids, int n, int id)
{
    int a = 0, b = n;
    while (a < b) {
        int mid = (a + b) / 2;
        if (ids[mid] < id) a = mid + 1;
        else b = mid;
    }
    return a;
}

// The original occurrence must be exactly one verified period.
// Each end, and the gap, must have exactly the same live state in
// exactly the same order. No other variable may cross the boundary.
static bool restore_steps(Compiler *c, Function *f, const int *ids, int n)
{
    Memo *m = c->memo;
    for (int k = 0; k < m->gaps; ++k) {
        const Gap *g = m->gap + k;
        int a = live_index(ids, n, g->first);
        int b = live_index(ids, n, g->first + g->count);
        int t = live_index(ids, n, g->at);
        Loop *l = f->loops;
        while (l && l->pc + c->inputs + l->size <= a) l = l->next;
        if (!l) return false;
        int start = l->pc + c->inputs;
        if (a < start || b - a != l->width || t < b || t >= start + l->size || (a - start) % l->width ||
            (t - start) % l->width || a < g->states)
            return false;
        int changing = 0;
        for (int i = 0; i < l->n; ++i) {
            Parameter *p = l->arg + i;
            if (p->result < 0) continue;
            int back = l->width - p->result;
            if (back > g->states || (a == start && p->from != g->first - back)) return false;
            ++changing;
        }
        if (changing != g->states) return false;
        for (int i = 1; i <= changing; ++i)
            if (ids[a - i] != g->first - i || ids[b - i] != g->first + g->count - i || ids[t - i] != g->at - i)
                return false;
        l->steps += g->copies;
        m->extra += g->copies * l->width;
    }
    return true;
}

static int find_loops(Compiler *c, Function *f, int length)
{
    if (length < 2 * STRIDE) return length;
    int *ids = mem_new((size_t)c->n, sizeof *ids);
    if (!ids) return length;
    int n = c->inputs;
    for (int i = 0; i < n; ++i) c->e[i].slot = i;
    for (int i = n; i < c->n; ++i)
        if (c->e[i].last) {
            ids[n] = i;
            c->e[i].slot = n++;
        }
    Loop candidate = {0};
    Loop **tail = &f->loops;
    int room = 256, budget = n * 20;
    // Prefer a boundary at the end of a conditional. Straight-line
    // recurrences have no such marker, so try every feasible period,
    // with an overall linear work bound even on failed comparisons.
    int next_select = c->inputs;
    for (int i = c->inputs; room && budget > 0 && i + 2 * STRIDE <= n; ++i) {
        const Expr *x = c->e + ids[i];
        if (x->upper != NO_BOUND || x->op == TO_REAL) continue;
        if (next_select < i) next_select = i;
        while (next_select < n && c->e[ids[next_select]].op != CHOOSE) ++next_select;
        bool branch = next_select < n && next_select - i < PERIOD;
        if (branch && (i == c->inputs || c->e[ids[i - 1]].op != CHOOSE || x->op == CHOOSE)) continue;
        for (int p = 1; p <= PERIOD && i + 2 * STRIDE * p <= n; ++p) {
            if (--budget < 0) break;
            if ((branch && c->e[ids[i + p - 1]].op != CHOOSE) || !same_op(x, c->e + ids[i + p]) ||
                !same_op(x, c->e + ids[i + STRIDE * p]) || !repeated(&candidate, c->e, ids, i, n, p, &budget))
                continue;
            Loop *l = mem_new(1, sizeof *l);
            if (!l) {
                room = 0;
                break;
            }
            *l = candidate;
            l->pc -= c->inputs;
            length -= l->size - 1;
            *tail = l;
            tail = &l->next;
            int extra = PARAMS + p + l->n;
            if (extra > f->scratch) f->scratch = extra;
            i += l->size - 1;
            --room;
            break;
        }
    }
    // A private handoff permits evaluating two successive loops
    // together. The boundary state must die within the second loop.
    for (Loop *l = f->loops; l && l->next; l = l->next) {
        Loop *to = l->next;
        int end = to->pc + to->size;
        if (!to->predicate_only || l->pc + l->size != to->pc || (to->next && to->next->pc < end + to->suffix)) continue;
        l->feeds = true;
        for (int i = 0; i < l->n; ++i) {
            Parameter *p = l->arg + i;
            if (p->result >= 0 && c->e[p->to].last > ids[end + c->inputs - 1]) l->feeds = false;
        }
    }
    if (c->memo && c->memo->gaps) c->memo->verified = restore_steps(c, f, ids, n);
    mem_free(ids);
    return length;
}

// Combine a shifted operand (with an optional mask) with its
// consumer. Bounds have already been established for the unfused
// graph. A shift never exceeds 31. No signed shift is performed.
static bool shifted_operand(const Compiler *c, Expr *x, int base, int delta, Code op)
{
    const Expr *v = c->e + delta;
    uint32_t mask = UINT32_MAX;
    if (!v->last && v->op == UANDC) {
        mask = (uint32_t)v->num;
        v = c->e + v->a;
    }
    if (v->last || (v->op != USHL && v->op != USHR)) return false;
    x->op = op + (v->op == USHR);
    x->a = base;
    x->b = v->a;
    x->factor = (uint32_t)v->num;
    // Logical shifts distribute over bitwise AND. Combine a mask on
    // either side of the shift, retaining a separately observed input.
    const Expr *raw = c->e + v->a;
    if (v->a != base && raw->op == UANDC && !raw->last) {
        uint32_t bits = (uint32_t)raw->num;
        mask &= v->op == USHL ? bits << x->factor : bits >> x->factor;
        x->b = raw->a;
    }
    x->num = mask;
    return true;
}

// Combine an integer binary operation and the immediately dependent
// constant operation. Both have already passed the range analysis.
// This avoids writing a temporary vector only to read it back.
static void fuse(Compiler *c, Expr *x)
{
    if (x->op == UMULC_ADD) {
        x->factor = x->slot;
        return;
    }
    if (x->op == UXOR || x->op == UOR || x->op == UAND || x->op == UADD) {
        Code op = x->op == UXOR ? UXOR_LSL : x->op == UOR ? UOR_LSL : x->op == UAND ? UAND_LSL : UADD_LSL;
        if (!shifted_operand(c, x, x->a, x->b, op)) shifted_operand(c, x, x->b, x->a, op);
        return;
    }
    if (x->op == MULC) {
        const Expr *v = c->e + x->a;
        if (!v->last && v->op == MUL && v->a != v->b) {
            x->op = SCALED_MUL;
            x->a = v->a;
            x->b = v->b;
        }
        return;
    }
    if (x->op != UADDC && x->op != UANDC && x->op != UREM && x->op != UREM32 && x->op != UREDUCE) return;
    const Expr *v = c->e + x->a;
    if (v->last) return;
    if (x->op == UADDC && v->op == UMUL) x->op = UMUL_ADD;
    else if (x->op == UADDC && v->op == UMULC) {
        x->op = UMULC_ADD;
        x->factor = (uint32_t)v->num;
    } else if (x->op == UANDC && v->op == UADDC) {
        x->op = UADD_CONST_MASK;
        x->factor = (uint32_t)v->num;
    } else if (x->op == UANDC && v->op == UADD) x->op = UADD_MASK;
    else if (x->op == UANDC && v->op == UXOR) x->op = UXOR_MASK;
    else if (x->op == UREM && v->op == UADD) x->op = UADD_REM;
    else if (x->op == UREM && v->op == UXOR) x->op = UXOR_REM;
    else if (x->op == UREM32 && v->op == UADD) x->op = UADD_REM32;
    else if (x->op == UREDUCE && v->op == UADD) x->op = UADD_REDUCE;
    else return;
    x->a = v->a;
    x->b = v->b;
}

// Enclose a linear expression by a center plus two signed coefficients
// of independent variables in [-1,1], and an absolute error. Equal
// symbols keep cancellation through translations and rotations. All
// other terms widen the error. This is only a proof about comparisons:
// surviving arithmetic still runs in its original binary64 order.
typedef struct {
    double mid, weight[2], error;
    int symbol[2], id;
} Form;

static double radius(Form a) { return fabs(a.weight[0]) + fabs(a.weight[1]) + a.error; }

// Each operation rounds at most three coefficients and the PDF value.
// Also cover the positive sums/products used to bound those errors,
// with room for underflow. Reject magnitudes approaching overflow.
static double allowance(double scale) { return 32 * DBL_EPSILON * scale + 32 * DBL_MIN; }

static Form linear_form(const Compiler *c, int i, const Form *cache, int mask)
{
    const Expr *v = c->e + i;
    Form x = {0};
    if (v->op == INPUT) {
        const double *d = c->domain + 2 * i;
        x.mid = .5 * d[0] + .5 * d[1];
        x.weight[0] = nextafter(fmax(x.mid - d[0], d[1] - x.mid), INFINITY);
        x.symbol[0] = i + 1;
    } else if (v->op == NUM) x.mid = v->num;
    else {
        if (v->op != ADD && v->op != SUB && v->op != ADDC && v->op != MULC && v->op != NEG) return x;
        x = cache[v->a & mask];
        if (x.id != v->a + 1) return (Form){0};
        double norm = fabs(x.mid) + radius(x);
        if (v->op == MULC || v->op == NEG) {
            double k = v->op == NEG ? -1 : v->num;
            x.mid *= k;
            x.weight[0] *= k;
            x.weight[1] *= k;
            x.error = x.error * fabs(k) + allowance(norm * fabs(k));
        } else if (v->op == ADDC) {
            x.mid += v->num;
            x.error += allowance(norm + fabs(v->num));
        } else {
            Form y = cache[v->b & mask];
            if (y.id != v->b + 1) return (Form){0};
            double k = v->op == ADD ? 1 : -1;
            x.error += y.error + allowance(norm + fabs(y.mid) + radius(y));
            x.mid += k * y.mid;
            for (int j = 0; j < 2; ++j) {
                int id = y.symbol[j];
                if (!id) continue;
                int t = x.symbol[0] && x.symbol[0] != id;
                if (x.symbol[t] && x.symbol[t] != id) x.error += fabs(y.weight[j]);
                else {
                    x.symbol[t] = id;
                    x.weight[t] += k * y.weight[j];
                }
            }
        }
        // Rebox accumulated errors as a new independent variable.
        // Its later uses may again cancel each other.
        if (x.error > 1e-8 * (1 + radius(x))) {
            double r = radius(x);
            x = (Form){.mid = x.mid, .weight = {r + allowance(r)}, .symbol = {i + 1}};
        }
    }
    if (fabs(x.mid) + radius(x) < DBL_MAX / 4) x.id = i + 1;
    else x.id = 0;
    return x;
}

static int selected(const Expr *e, int id)
{ return id >= 0 && e[id].op == CHOOSE && e[id].a == e[id].b ? e[id].a : id; }

static void resolve_choices(Compiler *c, Stack *s)
{
    // Only keep recent values. A miss or an inconclusive comparison
    // leaves that choice untouched. Remove redundant choices before
    // the usual liveness pass removes their unused dependencies.
    enum { SLOTS = 64 };
    Form cache[SLOTS] = {0};
    Expr *e = c->e;
    for (int i = 0; i < c->n; ++i) {
        Expr *v = e + i;
        v->a = selected(e, v->a);
        v->b = selected(e, v->b);
        v->c = selected(e, v->c);
        if (v->op == CHOOSE) {
            const Expr *cmp = e + v->c;
            if (cmp->op >= LT && cmp->op <= GE && e[cmp->b].op == NUM) {
                Form x = cache[cmp->a % SLOTS];
                if (x.id == cmp->a + 1) {
                    double k = e[cmp->b].num, d = x.mid - k;
                    double bound = radius(x) + allowance(fabs(x.mid) + fabs(k) + radius(x));
                    if (fabs(d) > bound) {
                        bool greater = cmp->op == GT || cmp->op == GE;
                        int src = (d > 0) == greater ? v->a : v->b;
                        v->a = v->b = src;
                    }
                }
            }
        }
        cache[i % SLOTS] = linear_form(c, i, cache, SLOTS - 1);
    }
    for (int i = 0; i < s->n; ++i) s->v[i] = selected(e, s->v[i]);
}

// Mark live expressions backwards. Emit a linear tape, recycling a register
// immediately after its last read. A destination never aliases its inputs.
static bool schedule(Compiler *c, Stack *s, Function *f)
{
    if (c->ordered && (!c->memo || !c->memo->gaps)) resolve_choices(c, s);
    for (int i = 0; i < f->outputs; ++i) {
        int id = real(c, s->v[i]);
        if (id < 0 || c->e[id].boolean) return false;
        c->e[id].last = INT_MAX;
        s->v[i] = id;
    }
    int length = 0;
    for (int i = c->n - 1; i >= c->inputs; --i) {
        if (!c->e[i].last) continue;
        ++length;
        fuse(c, c->e + i);
        Expr x = c->e[i];
        int src[] = {x.a, x.b, x.c};
        for (int j = 0; j < 3; ++j)
            if (src[j] >= 0 && !c->e[src[j]].last) c->e[src[j]].last = i;
    }
    length = find_loops(c, f, length);
    f->code = mem_new(length ? (size_t)length : 1, sizeof *f->code);
    if (!f->code) return false;
    // Look for a color projection whose only live nonconstant input
    // is a single real value. Count distinct last uses, not operands:
    // dup and indexed stack operations may refer to a value many times.
    int alive = 0;
    for (int i = 0; i < c->inputs; ++i) alive += c->e[i].last != 0;
    int available[MAX_REGS], n = 0;
    f->regs = c->inputs;
    Loop *next = f->loops;
    int skip = 0;
    for (int i = 0; i < c->n; ++i) {
        Expr *x = c->e + i;
        if (x->op == INPUT) {
            x->slot = i;
            continue;
        }
        if (!x->last) continue;
        if (!n && f->regs >= MAX_REGS) return false;
        x->slot = n ? available[--n] : f->regs++;
        // Still assign slots through a loop to keep the live-in and
        // live-out mapping, but only keep a single instruction for it.
        if (next && f->count == next->pc) {
            skip = next->size;
            f->code[f->length++] = (Instruction){.op = REPEAT, .imm.loop = next};
            next = next->next;
        }
        ++f->count;
        Instruction *op = NULL;
        if (skip) --skip;
        else {
            op = f->code + f->length++;
            *op = (Instruction){.op = (uint8_t)x->op, .d = (uint8_t)x->slot, .guarded = x->c >= 0, .imm.num = x->num};
            if (x->op == UADD_MASK || x->op == UXOR_MASK || x->op == UADD_REM || x->op == UADD_REM32 ||
                x->op == UADD_REDUCE)
                op->consumed = c->e[x->a].last == i && c->e[x->b].last == i;
            if ((x->op >= UADDC && x->op <= UREM) || x->op == UDIV || x->op >= UMUL_ADD) {
                uint32_t k = (uint32_t)x->num;
                op->imm.u.value = k;
                if (x->op == UREM32 || x->op == UADD_REM32) op->imm.u.reciprocal = (uint32_t)((UINT64_C(1) << 32) / k);
                else if (x->op == UREM || x->op == UDIV || x->op == UADD_REM || x->op == UXOR_REM) {
                    // A power of two already lowered to a mask or shift.
                    unsigned shift = 0;
                    for (uint32_t t = k; t > 1; t >>= 1) ++shift;
                    op->shift = (uint8_t)shift;
                    op->imm.u.reciprocal = (uint32_t)(((UINT64_C(1) << (32 + shift)) + k - 1) / k);
                } else if (x->op >= UOR_LSL && x->op <= UADD_LSR) op->shift = (uint8_t)x->factor;
                else op->imm.u.reciprocal = x->op == UMULC_ADD || x->op == UADD_CONST_MASK ? x->factor : 0;
            }
        }
        int src[] = {x->a, x->b, x->c};

        for (int j = 0; j < 3; ++j)
            if (src[j] >= 0) {
                Expr *v = c->e + src[j];
                if (op) {
                    if (!j) op->a = (uint8_t)v->slot;
                    else if (j == 1) op->b = (uint8_t)v->slot;
                    else op->c = (uint8_t)v->slot;
                }
                if (v->last == i) {
                    available[n++] = v->slot;
                    v->last = -1;
                    alive -= v->op != NUM;
                }
            }
        if (x->op != NUM && ++alive == 1 && x->upper == NO_BOUND && !x->boolean && op && !next &&
            length - f->length >= 6 && length - f->length <= 128) {
            f->cut = f->length;
            f->key = x->slot;
        }
    }
    if (f->cut) {
        bool costly = false;
        for (int j = f->cut; j < f->length; ++j) {
            Code op = f->code[j].op;
            if (op == SIN || op == COS || op == POWER || op == ATAN) costly = true;
        }
        if (!costly) f->cut = 0;
    }
    for (Loop *l = f->loops; l; l = l->next) {
        for (int j = 0; j < l->n; ++j) {
            Parameter *a = l->arg + j;
            a->from = c->e[a->from].slot;
            if (a->result >= 0) a->to = c->e[a->to].slot;
        }
    }
    for (int j = 0; j < f->outputs; ++j) { f->out[j] = c->e[s->v[j]].slot; }
    return true;
}

// A chain of updates (x,y) <- (y, (x op (a*y+b)) mod m) or its
// quadratic counterpart with y*y in place of a*y. The range analysis
// above has proved that the operations fit nonnegative PDF integers.
// Check dependencies and last uses on every edge, including the first
// and last steps. Never discard an intermediate needed by another user.
#if (defined(__AVX2__) || defined(__aarch64__)) && !defined(EMIPDF_SCALAR)
#define SHORT_CHAINS
enum { STRIP_BANKS = 4 };
typedef struct {
    uint16_t scale, add, scaled_inv;
    bool square;
    uint8_t dispatch;
} Update;

typedef struct {
    unsigned a, b, c, d, e, f;
} LinearPair;

struct Chain {
    Chain *next;
    int count;
    unsigned modulus;
    uint16_t inv;
    enum { MASKED, ODD_SHORT, WORDS } arithmetic;
    bool reduced;
    LinearPair before, after;
    Update update[];
};

static int update_sources(const Instruction *p, unsigned m)
{
    const Instruction *q = p + 1;
    if (!q->consumed ||
        (p->op != UMULC_ADD && p->op != UMULC && !((p->op == UMUL_ADD || p->op == UMUL) && p->a == p->b)))
        return -1;
    if (q->op == UADD_REM || q->op == UADD_REM32 || q->op == UADD_REDUCE) {
        if (m != q->imm.u.value || m < 3 || m > 65535) return -1;
    } else if (q->op == UADD_MASK || q->op == UXOR_MASK) {
        if (m != q->imm.u.value + 1 || m > 65536 || m < 2 || (m & (m - 1))) return -1;
    } else return -1;
    int x = q->a == p->d ? q->b : q->b == p->d ? q->a : -1;
    return x == p->d || x == p->a ? -1 : x;
}

static bool linear_update(const Instruction *p) { return p->op == UMULC_ADD || p->op == UMULC; }

static unsigned update_factor(const Instruction *p)
{
    if (p->op == UMULC) return p->imm.u.value;
    return p->op == UMULC_ADD ? p->imm.u.reciprocal : 0;
}

static unsigned update_bias(const Instruction *p)
{ return p->op == UMULC_ADD || p->op == UMUL_ADD ? p->imm.u.value : 0; }

// Use a centered representative of x*2^16 modulo an odd m. Keep
// unsigned storage for the low half even when the value is negative.
static uint16_t encoded(uint32_t x, unsigned m)
{
    unsigned v = ((x % m) << 16) % m;
    return (uint16_t)(v > m / 2 ? v - m : v);
}

// Affine stretches between quadratic terms can be folded at compile
// time. Each map sends (x,y) to (a*x+b*y+c, d*x+e*y+f) modulo m.
// All coefficients stay below m <= 65536, so a product and two
// addends fit (at most m*m-1). The changes of basis between squares
// below use smaller odd moduli and check every required inverse.
static unsigned unit_inverse(unsigned v, unsigned m)
{
    int a = (int)m, b = (int)v, s = 0, t = 1;
    while (b) {
        int q = a / b, r = a % b, u = s - q * t;
        a = b;
        b = r;
        s = t;
        t = u;
    }
    return a == 1 ? (unsigned)(s + (int)m) % m : 0;
}

static const LinearPair identity_pair = {1, 0, 0, 0, 1, 0};

static LinearPair linear_terms(const Instruction *p, int *pos, int n, unsigned m)
{
    LinearPair z = identity_pair;
    for (; *pos < n; ++*pos) {
        const Instruction *op = p + 2 * (*pos);
        if (!linear_update(op) || op[1].op == UXOR_MASK) break;
        unsigned a = update_factor(op) % m, b = update_bias(op) % m;
        z = (LinearPair){z.d, z.e, z.f, (z.a + a * z.d) % m, (z.b + a * z.e) % m, (z.c + a * z.f + b) % m};
    }
    return z;
}

// Maintain x = A*u + B*v + C and y = E*v. A square step followed
// by an affine map T gives new y = T.d*y + T.e*(x+y*y+k) + T.f.
// Its linear term in v disappears after translating v by
// (B + T.d*E/T.e) / (2*E*E). Fold the translation back into the
// preceding constant. The new variables are (v, v*v + h*u + k').
// The nonzero scale T.e*E*E is carried in the next coordinate map.
static int reduce_updates(Chain *c, const Instruction *p, int count)
{
    unsigned m = c->modulus, inv = 1;
    int i = 0, n = 0;
    c->before = linear_terms(p, &i, count, m);
    if (i == count) {
        c->count = 0;
        return count;
    }
    if (c->arithmetic != ODD_SHORT) return 0;
    LinearPair z = identity_pair;
    while (i < count) {
        unsigned k = update_bias(p + 2 * i++) % m;
        int start = i;
        LinearPair t = linear_terms(p, &i, count, m);
        unsigned ie = unit_inverse(t.e, m);
        if (!ie) {
            t = identity_pair;
            ie = 1;
            i = start;
        }
        unsigned scale = z.e * z.e % m, inverse = inv * inv % m;
        unsigned shift = (z.b + t.d * ie % m * z.e) % m * inverse % m * ((m + 1) / 2) % m;
        if (n) {
            Update *prev = c->update + n - 1;
            prev->add = (uint16_t)((prev->add + shift) % m);
        } else c->before.f = (c->before.f + shift) % m;
        unsigned x = (z.c + m * m - z.b * shift) % m, y = (m * m - z.e * shift) % m;
        inv = ie * inverse % m;
        unsigned d = ((t.d * y + t.e * ((x + y * y + k) % m) + t.f) % m) * inv % m;
        c->update[n++] = (Update){.scale = (uint16_t)(z.a * inverse % m), .add = (uint16_t)d};
        unsigned ratio = t.b * ie % m;
        unsigned w = (t.a + m * m - ratio * t.d) % m;
        z = (LinearPair){w * z.e % m, t.b * scale % m, (w * y + t.c + m * m - ratio * t.f) % m, 0, t.e * scale % m, 0};
        if (i == start && i < count && linear_update(p + 2 * i)) break;
    }
    // A dense sequence of squares already needs fewer multiplications
    // in the original basis. Keep it there.
    if (i < 16 || n * 3 > i * 2) return 0;
    c->reduced = true;
    c->count = n;
    c->after = z;
    for (int j = 0; j < n; ++j) {
        Update *r = c->update + j;
        r->scale = encoded(r->scale, m);
#if defined(__aarch64__) && defined(__ARM_FEATURE_QRDMX)
        // Avoid half-integer products in the signed rounded accumulator.
        // Adding or subtracting m preserves the residue and keeps |k| <= m.
        if (!(r->scale & 1)) r->scale = (uint16_t)(r->scale + (r->scale > INT16_MAX ? m : -m));
#endif
        r->add = encoded(r->add, m);
        r->scaled_inv = (uint16_t)(r->scale * (unsigned)c->inv);
    }
    return i;
}

enum { SELF = 1, EXCLUSIVE = 2 };

static void pack_chains(Function *f)
{
    int n = 0, verified = 0;
    for (int i = 0; i < f->length;) {
        Instruction *p = f->code + i;
        if (f->length - i >= 32 && (linear_update(p) || p->op == UMUL_ADD || p->op == UMUL)) {
            bool mask = p[1].op == UADD_MASK || p[1].op == UXOR_MASK;
            unsigned m = p[1].imm.u.value + mask;
            bool small = (m & 1) && m <= 4096;
            int x = update_sources(p, m), y = p->a;
            int k = 0, a = x, b = y;
            // Keep the edge proof for a suffix split by a non-unit.
            if (i < verified) k = (verified - i) / 2;
            while (i >= verified && x >= 0 && k < (f->length - i) / 2) {
                Instruction *s = p + 2 * k;
                if (s->a != b || update_sources(s, m) != a) break;
                a = b;
                b = s[1].d;
                ++k;
            }
            if (k >= 16) {
                verified = i + 2 * k;
                // Bound each temporary packet independently, even if a
                // run contains many singular changes of coordinates.
                if (small && k > 16384) k = 16384;
                // Leave up to three trailing operations on the ordinary
                // tape when they do not fill a whole packet.
                if (mask) k -= k % 4;
                Chain *c = mem_new(1, sizeof *c + (size_t)k * sizeof(Update));
                if (!c) {
                    memmove(f->code + n, p, (size_t)(f->length - i) * sizeof *p);
                    n += f->length - i;
                    break;
                }
                c->count = k;
                c->modulus = m;
                c->arithmetic = mask ? MASKED : small ? ODD_SHORT : WORDS;
                c->next = f->chains;
                f->chains = c;
                unsigned inv = 1;
                // Lift the inverse of an odd number one power of two
                // at a time by squaring the residual.
                if (small)
                    for (int j = 0; j < 4; ++j) inv *= 2 - m * inv;
                c->inv = (uint16_t)inv;
                c->reduced = false;
                int used = reduce_updates(c, p, k);
                // Limit the extra register storage to 144 KiB per
                // worker. Only long branchy packets repay widening.
                if (!used && mask && k >= 128 && !f->loops && !f->scratch && f->regs <= 24) f->wide = true;
                if (used) {
                    k = used;
                    Chain *shorter = mem_resize(c, 1, sizeof *c + (size_t)c->count * sizeof(Update));
                    if (shorter) c = f->chains = shorter;
                } else
                    for (int j = 0; j < k; ++j) {
                        Instruction *s = p + 2 * j;
                        uint32_t u = update_factor(s), v = update_bias(s);
                        Update *r = c->update + j;
                        r->scale = small ? encoded(u, m) : (uint16_t)(mask ? u : u % m);
                        r->add = small ? encoded(v, m) : (uint16_t)(mask ? v : v % m);
                        r->scaled_inv = (uint16_t)(r->scale * inv);
                        r->square = !linear_update(s);
                        r->dispatch = 0;
                        if (mask) {
                            unsigned op = r->square * SELF + (s[1].op == UXOR_MASK) * EXCLUSIVE;
                            c->update[j - j % 4].dispatch |= (uint8_t)(op << (2 * (j % 4)));
                        }
                    }
                a = p[2 * k - 2].a;
                b = p[2 * k - 1].d;
                f->code[n++] = (Instruction){.op = CHAIN, .a = x, .b = y, .c = a, .d = b, .imm.chain = c};
                i += 2 * k;
                continue;
            }
        }
        f->code[n++] = *p;
        ++i;
    }
    if (n < f->length) {
        f->cut = 0;
        Instruction *shorter = mem_resize(f->code, (size_t)n, sizeof *shorter);
        if (shorter) f->code = shorter;
        f->length = n;
    }
}
#endif

// A single use as either operand gives a path through a binary
// expression. A repeated use needs both copies and stays separate.
static int other_input(const Instruction *op, int reg)
{
    if ((op->a == reg) == (op->b == reg)) return -1;
    return op->a == reg ? op->b : op->a;
}

static int direction(const Instruction *sum, int product) { return sum->op != SUB ? 0 : sum->a == product ? 1 : 2; }

enum { SUM_FIRST, DIFFERENCE_FIRST, FOUR_FACTORS, SUM_LAST, DIFFERENCE_LAST, SUBTRACT_PRODUCT };

// Schedule straight-line scalar expressions as vector passes. A pass
// can read the original operands directly when its intermediate
// registers have no later reader. Preserve every rounded operation,
// including signs of zero, and retain the original graph for loop
// proofs. The following instruction words hold any extra constants.
static int combine_pass(Instruction *p, int n, const bool *live, Instruction *merge)
{
    const Instruction *last = p + n - 1;
    int dst = last->d;
    // Two opposite shifts feeding one binary operation, or consecutive
    // self-XOR shifts. Accept either direction and optional translation
    // and mask. Every elided result must be dead after the last word.
    bool post = last->op == UANDC || last->op == UADDC || last->op == UADD_CONST_MASK;
    if (n >= 2 + post) {
        const Instruction *q = last - post, *r = q - 1;
        if (q->op >= UOR_LSL && q->op <= UADD_LSR && r->d == q->a &&
            (!post || (last->a == q->d && (!live[q->d] || q->d == dst))) && (!live[r->d] || r->d == dst)) {
            bool left = !((q->op - UOR_LSL) & 1);
            if (r->op == (left ? USHR : USHL) && q->b != r->d) {
                *merge = (Instruction){.op = FUNNEL, .a = r->a, .b = q->b, .d = dst, .shift = (uint8_t)r->imm.u.value};
                return 2 + post;
            }
            if ((q->op == UXOR_LSL || q->op == UXOR_LSR) && q->a == q->b && (r->op == UXOR_LSL || r->op == UXOR_LSR) &&
                r->a == r->b) {
                *merge = *r;
                merge->op = r->op == UXOR_LSL ? XOR_LEFT : XOR_RIGHT;
                merge->d = dst;
                return 2 + post;
            }
        }
    }
    // A constant product followed by a reduction can use one
    // vector pass. The second word keeps the checked divisor and
    // its reciprocal. Retain the intermediate if another user exists.
    if (n >= 2 && (!live[last[-1].d] || last[-1].d == dst)) {
        const Instruction *mul = last - 1;
        if ((mul->op == UMULC || mul->op == UMULC_ADD) && (last->op == UADD_REM || last->op == UADD_REM32) &&
            ((mul->d == last->a) != (mul->d == last->b))) {
            int b = mul->d == last->a ? last->b : last->a;
            uint32_t scale = mul->op == UMULC ? mul->imm.u.value : mul->imm.u.reciprocal;
            uint32_t bias = mul->op == UMULC ? 0 : mul->imm.u.value;
            *merge = (Instruction){.op = SCALED_RESIDUE, .a = mul->a, .b = b, .d = dst, .imm.u = {scale, bias}};
            return 2;
        }
        if (mul->op == UMULC_ADD && (last->op == UREM || last->op == UREM32) && mul->d == last->a) {
            *merge = (Instruction){.op = BIASED_RESIDUE, .a = mul->a, .d = dst, .imm = mul->imm};
            return 2;
        }
    }
    // Fuse two dependent scaled sums if both products and the middle
    // sum are dead. Keep the two subtraction directions independent.
    if (n >= 4 && (last->op == ADD || last->op == SUB)) {
        const Instruction *u = last - 3, *sum = last - 2, *v = last - 1;
        if (u->op == MULC && (sum->op == ADD || sum->op == SUB) && v->op == MULC && v->a == sum->d &&
            (!live[u->d] || u->d == dst) && (!live[sum->d] || sum->d == dst) && (!live[v->d] || v->d == dst)) {
            int b = other_input(sum, u->d), c = other_input(last, v->d);
            if (b >= 0 && c >= 0 && c != u->d && c != sum->d) {
                *merge = (Instruction){.op = DOUBLE_SCALE,
                                       .a = u->a,
                                       .b = b,
                                       .c = c,
                                       .d = dst,
                                       .imm = u->imm,
                                       .shift = 4 * direction(sum, u->d) + direction(last, v->d)};
                return 4;
            }
        }
    }
    // Products with an optional leading or trailing sum. The fourth
    // input occupies the otherwise unused immediate. Its value must
    // come from outside the group, just like the other three.
    if (n >= 3 && last[-1].op == MUL && (!live[last[-1].d] || last[-1].d == dst) &&
        (!live[last[-2].d] || last[-2].d == dst)) {
        const Instruction *first = last - 2, *middle = last - 1;
        if ((first->op == MUL && (last->op == ADD || last->op == SUB || last->op == MUL)) ||
            ((first->op == ADD || first->op == SUB) && last->op == MUL)) {
            int c = other_input(middle, first->d), r = other_input(last, middle->d);
            if (c >= 0 && r >= 0 && r != first->d) {
                int mode = first->op == ADD   ? SUM_FIRST
                           : first->op == SUB ? DIFFERENCE_FIRST
                           : last->op == MUL  ? FOUR_FACTORS
                                              : SUM_LAST + direction(last, middle->d);
                *merge = (Instruction){.op = PRODUCT4,
                                       .a = first->a,
                                       .b = first->b,
                                       .c = c,
                                       .d = dst,
                                       .shift = mode,
                                       .imm.u.value = (uint32_t)r};
                return 3;
            }
        }
    }
    if (n >= 3 && last->op == ADDC && last[-1].op == ABS && last[-2].op == MUL && last->a == last[-1].d &&
        last[-1].a == last[-2].d && (!live[last[-1].d] || last[-1].d == dst) &&
        (!live[last[-2].d] || last[-2].d == dst)) {
        *merge = (Instruction){.op = ABS_PRODUCT, .a = last[-2].a, .b = last[-2].b, .d = dst, .imm = last->imm};
        return 3;
    }
    bool offset = last->op == ADDC;
    const Instruction *sum = last;
    if (offset) {
        if (n < 4 || last->a != last[-1].d || (last->a != dst && live[last->a])) return 0;
        --sum;
    }
    if (sum->op == ADD || sum->op == SUB) {
        int sub = sum->op == SUB;
        if (n >= 3 + offset) {
            const Instruction *m = sum - 2, *r = sum - 1;
            if (m->op == MULC && r->op == MULC && m->d != r->a && m->d != r->d && (!live[m->d] || m->d == dst) &&
                (!live[r->d] || r->d == dst) &&
                ((sum->a == m->d && sum->b == r->d) || (sum->a == r->d && sum->b == m->d))) {
                *merge = (Instruction){.op = LINEAR,
                                       .a = m->a,
                                       .b = r->a,
                                       .d = dst,
                                       .shift = sub ? (sum->a == m->d ? 1 : 2) : 0,
                                       .imm = m->imm};
                return 3 + offset;
            }
        }
        if (offset || n < 2) return 0;
        const Instruction *m = sum - 1;
        if ((m->op == MULC || m->op == MUL) && (!live[m->d] || m->d == dst) && other_input(sum, m->d) >= 0) {
            int v = other_input(sum, m->d);
            *merge = (Instruction){.op = m->op == MULC ? SCALE_SUM : PRODUCT_SUM,
                                   .a = m->a,
                                   .b = v,
                                   .c = m->b,
                                   .d = dst,
                                   .imm = m->imm,
                                   .shift = direction(sum, m->d)};
            return 2;
        }
    }
    // A masked increment is a single vector pass even for a branch
    // whose condition changes on every iteration and in every lane.
    if (n >= 3 && last->op == CHOOSE) {
        const Instruction *cmp = last - 2, *inc = last - 1;
        if ((cmp->op == LT || cmp->op == GT) && inc->op == ADDC && cmp->d == last->c && inc->a == last->b &&
            inc->d == last->a && inc->d != cmp->d && cmp->d != inc->a && inc->d != inc->a &&
            (!live[cmp->d] || cmp->d == dst) && (!live[inc->d] || inc->d == dst)) {
            *merge = (Instruction){.op = MASK_SUM,
                                   .a = cmp->a,
                                   .b = cmp->b,
                                   .c = inc->a,
                                   .d = dst,
                                   .shift = cmp->op == GT,
                                   .imm = inc->imm};
            if (n >= 4 && last[-3].op == NUM && last[-3].d == cmp->b && cmp->b != cmp->a && cmp->b != inc->a &&
                (!live[cmp->b] || cmp->b == dst)) {
                if (n >= 5 && last[-4].op == ABS && last[-4].d == cmp->a && cmp->a != inc->a &&
                    (!live[cmp->a] || cmp->a == dst)) {
                    merge->a = last[-4].a;
                    return 5;
                }
                return 4;
            }
            return 3;
        }
    }
    return 0;
}

// A zero slot is also a valid register. In an immediate instruction
// it denotes an absent operand, so it must not extend a live range.
static bool one_source(Code op)
{
    return one_operand(op) || (op >= ADDC && op <= DIVC) || (op >= UADDC && op <= UREM) || op == UDIV || op == CVI ||
           op == INOT || op == UREDUCE || op == UREM32 || op == UMULC_ADD || op == UADD_CONST_MASK;
}

static void combine_passes(Instruction *p, int n, bool live[256])
{
    while (n > 0) {
        Instruction merged;
        int count = combine_pass(p, n, live, &merged);
        int start = n - (count ? count : 1);
        while (n > start) {
            const Instruction *t = p + --n;
            if (t->op == CHAIN || t->op == REPEAT) {
                memset(live, 1, 256 * sizeof *live);
                continue;
            }
            live[t->d] = false;
            if (t->op == NUM) continue;
            live[t->a] = true;
            if (t->b || !one_source((Code)t->op)) live[t->b] = true;
            if (t->guarded || t->op == CHOOSE || t->op == UCHOOSE) live[t->c] = true;
        }
        if (count) {
            merged.consumed = (uint8_t)(count - 1);
            if (merged.op == MASK_SUM && count == 4) p[start + 1].imm = p[start].imm;
            p[start] = merged;
        }
    }
}

// Loop discovery numbers every expression separately. The alternating
// halves only exchange the state variables. Keep those slots fixed
// and recycle the other vector registers after their last read, so
// the hot working set scales with simultaneous values.
static void reuse_temporaries(const Loop *l, Instruction *p)
{
    enum { SLOTS = PARAMS + PERIOD };
    uint8_t last[SLOTS] = {0}, busy[SLOTS] = {0}, slot[SLOTS];
    for (int j = 0; j < SLOTS; ++j) slot[j] = (uint8_t)j;
    for (int j = 0; j < l->n; ++j) {
        busy[j] = UINT8_MAX;
        if (l->arg[j].result >= 0) busy[PARAMS + l->arg[j].result] = UINT8_MAX;
    }
    for (int i = 0; i < l->width; i += 1 + p[i].consumed) {
        Instruction t = p[i];
        last[t.a] = (uint8_t)(i + 1);
        last[t.b] = (uint8_t)(i + 1);
        last[t.c] = (uint8_t)(i + 1);
        if (t.op == PRODUCT4) last[t.imm.u.value] = (uint8_t)(i + 1);
    }
    for (int i = 0; i < l->width; i += 1 + p[i].consumed) {
        Instruction *t = p + i;
        t->a = slot[t->a];
        t->b = slot[t->b];
        t->c = slot[t->c];
        if (t->op == PRODUCT4) t->imm.u.value = slot[t->imm.u.value];
        if (busy[t->d] == UINT8_MAX) continue;
        // Non-state destinations increase in instruction order, so
        // the original slot is always available as a last resort.
        int j = 0;
        while (j < t->d && busy[j] > i) ++j;
        busy[j] = last[t->d];
        slot[t->d] = (uint8_t)j;
        t->d = (uint8_t)j;
    }
}

static void schedule_passes(Function *f)
{
    bool live[256] = {false};
    for (int j = 0; j < f->outputs; ++j) live[f->out[j]] = true;
    // A compacted projection and a predicate computed by paired()
    // can each resume partway through the tape. A vector pass must
    // never span either entry point. In particular keep the final
    // predicate separate from the counter update that consumes it.
    int end = f->length;
    for (int i = f->length - 1; i >= 0; --i) {
        if (f->code[i].op == REPEAT) {
            const Loop *l = f->code[i].imm.loop;
            int resume = i + 1 + l->suffix;
            if (l->predicate_only && resume < end) {
                combine_passes(f->code + resume, end - resume, live);
                end = resume;
            }
        }
        if (i == f->cut) {
            combine_passes(f->code + i, end - i, live);
            end = i;
        }
    }
    if (end) combine_passes(f->code, end, live);
    for (Loop *l = f->loops; l; l = l->next) {
        memcpy(l->passes, l->body, (size_t)(2 * l->width) * sizeof(Instruction));
        for (int part = 0; part < 2; ++part) {
            memset(live, 0, sizeof live);
            for (int j = 0; j < l->n; ++j) {
                const Parameter *a = l->arg + j;
                if (a->result >= 0) live[part ? j : PARAMS + a->result] = true;
            }
            Instruction *p = l->passes + part * l->width;
            combine_passes(p, l->width, live);
            reuse_temporaries(l, p);
        }
    }
}

static bool intervals(const double *v, int n)
{
    for (int i = 0; i < 2 * n; i += 2)
        if (!isfinite(v[i]) || !isfinite(v[i + 1]) || v[i] > v[i + 1]) return false;
    return true;
}

static bool dynamic_program(Function *f, const Bytes *code, int count);

#ifndef EMIPDF_NO_FUNCTION_PREFIX
// Literal operands of roll, copy and index do not survive into the
// live graph. Continue prefix matching after those operands disappear,
// so different stack spellings can still share a computation. Only
// earlier, exactly equal operations are reused. The first mismatch
// ends sharing and later uses of the matched values are redirected.
static void share_live_prefix(Compiler *c, Stack *s, int count, const int *start, const int *matched)
{
    Expr *e = c->e;
    for (int j = 0; j < s->n; ++j) e[s->v[j]].last = s->v[j];
    for (int i = c->n - 1; i >= c->inputs; --i)
        if (e[i].last) {
            const int from[] = {e[i].a, e[i].b, e[i].c};
            for (int j = 0; j < 3; ++j)
                if (from[j] >= 0) e[from[j]].last = from[j];
        }
    for (int k = 1; k < count; ++k) {
        int prior = matched[k];
        int end = k + 1 < count ? start[k + 1] : c->n;
        for (int i = start[k]; i < end; ++i) {
            Expr *x = e + i;
            if (!x->last) continue;
            if (x->a >= 0) x->a = e[x->a].last;
            if (x->b >= 0) x->b = e[x->b].last;
            if (x->c >= 0) x->c = e[x->c].last;
            while (prior < start[1] && !e[prior].last) ++prior;
            if (prior < start[1] && same_expression(x, e + prior)) x->last = prior++;
            else prior = start[1];
        }
    }
    for (int j = 0; j < s->n; ++j) s->v[j] = e[s->v[j]].last;
    for (int i = 0; i < c->n; ++i) e[i].last = 0;
}
#endif

static Function *compile_pass(const Bytes *code, int count, int inputs, int outputs, const double *domain,
                              const double *range, bool reuse)
{
    if (!intervals(domain, inputs) || !intervals(range, outputs)) return NULL;
    Compiler c = {.inputs = inputs, .domain = domain, .limit = MAX_EXPR * (count > 3 ? 3 : count), .guard = -1};
    Stack s = {0};
    Function *f = mem_zero(1, sizeof *f);
    if (!f) return NULL;
    f->inputs = inputs;
    f->outputs = outputs;
    memcpy(f->domain, domain, 2 * inputs * sizeof(double));
    memcpy(f->range, range, 2 * outputs * sizeof(double));
    if (reuse && count == 1 && code->len >= 16384) {
        c.memo = mem_zero(1, sizeof *c.memo);
        if (c.memo) c.memo->budget = code->len * 64;
    }
#ifndef EMIPDF_NO_FUNCTION_PREFIX
    int start[CHANNELS], matched[CHANNELS];
#endif
    Expr in = expression(INPUT, -1, -1, -1, 0, NO_BOUND, false);
    bool ok = true;
    for (int i = 0; i < inputs; ++i) ok = ok && node(&c, in) == i;
    for (int i = 0; ok && i < count; ++i) {
        memset(c.literals, 0, sizeof c.literals);
        c.next = inputs;
#ifndef EMIPDF_NO_FUNCTION_PREFIX
        start[i] = c.prefix = c.n;
#endif
        Lexer lex = lexer(code[i]);
        Stack t = {.n = inputs};
        for (int j = 0; j < inputs; ++j) t.v[j] = j;
        ok = token(&lex).kind == PROC && compile_block(&c, &lex, &t, 0) && token(&lex).kind == END &&
             t.n == outputs / count;
        for (int j = 0; ok && j < t.n; ++j) ok = push(&s, t.v[j]);
#ifndef EMIPDF_NO_FUNCTION_PREFIX
        matched[i] = c.next;
#endif
    }
#ifndef EMIPDF_NO_FUNCTION_PREFIX
    if (ok && count > 1) share_live_prefix(&c, &s, count, start, matched);
#endif
    if (ok) ok = schedule(&c, &s, f);
    else if (c.dynamic) ok = dynamic_program(f, code, count);
    if (c.memo && c.memo->gaps) {
        if (!ok || !c.memo->verified || c.n > c.limit - c.memo->omitted) {
            mem_free(c.memo);
            mem_free(c.e);
            function_drop(f);
            return compile_pass(code, count, inputs, outputs, domain, range, false);
        }
        f->count += c.memo->extra;
    }
    mem_free(c.memo);
    mem_free(c.e);
    if (!ok) {
        function_drop(f);
        return NULL;
    }
#ifdef SHORT_CHAINS
    if (f->kind == TAPE && f->length >= 32) pack_chains(f);
#endif
    if (f->kind == TAPE) schedule_passes(f);
    return f;
}

static Function *function_compile_n(Bytes code, int m, int n, const double *domain, const double *range)
{
    if (m < 1 || m > CHANNELS || n < 1 || n > CHANNELS || !domain || !range || !code.data || code.len > (32u << 20))
        return NULL;
    return compile_pass(&code, 1, m, n, domain, range, true);
}

Function *function_compile(Bytes code, const double domain[4], const double range[6])
{ return function_compile_n(code, 2, 3, domain, range); }

typedef struct {
    File *file;
    int nodes, instructions;
    size_t bytes;
} Loader;

static bool read_values(File *file, Obj a, double *out, int count)
{
    if (a.kind != ARRAY) return false;
    Lexer s = elements(a);
    for (int i = 0; i < count; ++i) {
        Obj v = resolve(file, object(&s));
        if (v.kind != NUMBER || !isfinite(v.num)) return false;
        out[i] = v.num;
    }
    return token(&s).kind == END;
}

static bool load_data(Loader *l, Obj dict, Buffer *data)
{
    size_t max = 32u << 20;
    if (max > l->bytes) max = l->bytes;
    if (!max || !decode_stream(l->file, dict, data, max)) return false;
    l->bytes -= data->len;
    return true;
}

static Function *calculators(Loader *l, const Obj *dict, int parts, int m, int n)
{
    Buffer data[CHANNELS] = {0};
    if (parts < 1 || parts > CHANNELS) return NULL;
    Bytes code[CHANNELS] = {0};
    double domain[2 * CHANNELS], range[2 * CHANNELS];
    Function *f = NULL;
    for (int i = 0; i < parts; ++i) {
        double d[2 * CHANNELS];
        if (!read_values(l->file, get(l->file, dict[i], "Domain"), d, 2 * m) ||
            !read_values(l->file, get(l->file, dict[i], "Range"), range + 2 * i, 2 * n / parts))
            return NULL;
        if (!i) memcpy(domain, d, 2 * m * sizeof(double));
        else if (memcmp(domain, d, 2 * m * sizeof(double))) return NULL;
    }
    for (int i = 0; i < parts; ++i) {
        if (!load_data(l, dict[i], data + i)) goto done;
        code[i] = bytes(data + i);
    }
    f = compile_pass(code, parts, m, n, domain, range, true);
    if (f) {
        if (f->count > l->instructions) {
            function_drop(f);
            f = NULL;
        } else l->instructions -= f->count;
    }
done:
    for (int i = 0; i < parts; ++i) discard(data + i);
    return f;
}

static size_t sample_layout(Function *f, double bits, double order, const double *sizes)
{
    if ((bits != 1 && bits != 2 && bits != 4 && bits != 8 && bits != 12 && bits != 16 && bits != 24 && bits != 32) ||
        (order != 1 && order != 3))
        return 0;
    f->kind = SAMPLED;
    f->bits = (int)bits;
    f->order = (int)order;
    int m = f->inputs, n = f->outputs;
    f->encode = mem_zero(2 * m, sizeof(double));
    if (!f->encode) return 0;
    size_t total = n * f->bits;
    int work = n;
    for (int i = 0; i < m; ++i) {
        if (sizes[i] < 1 || sizes[i] > INT32_MAX || sizes[i] != trunc(sizes[i]) ||
            f->domain[2 * i] >= f->domain[2 * i + 1])
            return 0;
        int k = f->size[i] = (int)sizes[i];
        if (total > (32u << 23) / (size_t)k) return 0;
        total *= k;
        f->encode[2 * i + 1] = k - 1;
        if (k > 1) work *= f->order == 3 && k > 2 ? 4 : 2;
        if (work > (1 << 20)) return 0;
    }
    f->count = work;
    return (total + 7) / 8;
}

static bool sampled(Loader *l, Function *f, Obj dict)
{
    File *file = l->file;
    Obj bits = get(file, dict, "BitsPerSample"), order = get(file, dict, "Order");
    double sizes[CHANNELS];
    int m = f->inputs, n = f->outputs;
    if (bits.kind != NUMBER || (order.kind && order.kind != NUMBER) ||
        !read_values(file, get(file, dict, "Size"), sizes, m))
        return false;
    size_t need = sample_layout(f, bits.num, order.kind ? order.num : 1, sizes);
    if (!need) return false;
    Obj enc = get(file, dict, "Encode"), dec = get(file, dict, "Decode");
    if (enc.kind && !read_values(file, enc, f->encode, 2 * m)) return false;
    if (dec.kind) {
        if (!read_values(file, dec, f->decode, 2 * n)) return false;
    } else memcpy(f->decode, f->range, 2 * n * sizeof(double));
    return load_data(l, dict, &f->samples) && f->samples.len >= need;
}

static bool set_power(Function *f, double power)
{
    if (f->inputs != 1 || !isfinite(power) || (power != trunc(power) && f->domain[0] < 0) ||
        (power < 0 && f->domain[0] <= 0 && f->domain[1] >= 0))
        return false;
    f->kind = EXPONENTIAL;
    f->power = power;
    f->c1[0] = 1;
    f->count = f->outputs + 1;
    return true;
}

static bool exponential(File *file, Function *f, Obj dict)
{
    Obj power = get(file, dict, "N"), a = get(file, dict, "C0"), b = get(file, dict, "C1");
    if (power.kind != NUMBER || !set_power(f, power.num)) return false;
    return ((!a.kind && f->outputs == 1) || read_values(file, a, f->c0, f->outputs)) &&
           ((!b.kind && f->outputs == 1) || read_values(file, b, f->c1, f->outputs));
}

static Function *load_single(Loader *l, Obj dict, int m, int n, int depth);

static bool child_size(Function *f, const Function *sub)
{
    int regs = sub->regs + sub->scratch;
    if (regs > f->regs) f->regs = regs;
    if (f->count > INT_MAX - sub->count) return false;
    f->count += sub->count;
    return true;
}

static bool child(Loader *l, Function *f, Obj dict, int n, int depth)
{
    Function *sub = load_single(l, dict, f->inputs, n, depth);
    if (!sub) return false;
    f->children[f->pieces++] = sub;
    return child_size(f, sub);
}

static bool stitching(Loader *l, Function *f, Obj dict, int depth)
{
    Obj pieces = get(l->file, dict, "Functions");
    if (f->inputs != 1 || pieces.kind != ARRAY) return false;
    f->kind = STITCHING;
    int k = 0;
    Lexer s = elements(pieces);
    for (;;) {
        Obj piece = object(&s);
        if (!piece.kind) break;
        if (piece.kind == INVALID || ++k > l->nodes) return false;
    }
    if (!k) return false;
    f->children = mem_zero(k, sizeof *f->children);
    f->bounds = mem_new(k + 1, sizeof(double));
    f->encode = mem_new(2 * k, sizeof(double));
    if (!f->children || !f->bounds || !f->encode ||
        !read_values(l->file, get(l->file, dict, "Bounds"), f->bounds + 1, k - 1) ||
        !read_values(l->file, get(l->file, dict, "Encode"), f->encode, 2 * k))
        return false;
    f->bounds[0] = f->domain[0];
    f->bounds[k] = f->domain[1];
    s = elements(pieces);
    for (int i = 0; i < k; ++i) {
        if (!(f->bounds[i] < f->bounds[i + 1]) || !child(l, f, resolve(l->file, object(&s)), f->outputs, depth + 1))
            return false;
    }
    return true;
}

static Function *load_single(Loader *l, Obj dict, int m, int n, int depth)
{
    if (depth > 16 || --l->nodes < 0 || dict.kind != DICT) return NULL;
    File *file = l->file;
    Obj type = get(file, dict, "FunctionType");
    if (type.kind != NUMBER) return NULL;
    if (type.num == 4) return calculators(l, &dict, 1, m, n);

    Function *f = mem_zero(1, sizeof *f);
    if (!f) return NULL;
    f->inputs = m;
    f->outputs = n;
    f->regs = 1;
    Obj range = get(file, dict, "Range");
    if (!read_values(file, get(file, dict, "Domain"), f->domain, 2 * m) || !intervals(f->domain, m)) goto fail;
    if (range.kind || type.num == 0) {
        if (!read_values(file, range, f->range, 2 * n) || !intervals(f->range, n)) goto fail;
    } else
        for (int j = 0; j < n; ++j) {
            f->range[2 * j] = -DBL_MAX;
            f->range[2 * j + 1] = DBL_MAX;
        }
    if ((type.num == 0 && sampled(l, f, dict)) || (type.num == 2 && exponential(file, f, dict)) ||
        (type.num == 3 && stitching(l, f, dict, depth)))
        return f;
fail:
    function_drop(f);
    return NULL;
}

static Function *function_load_n(File *file, Obj fn, int m, int n)
{
    if (m < 1 || m > CHANNELS || n < 1 || n > CHANNELS) return NULL;
    Loader l = {file, 1024, MAX_EXPR * 3, 128u << 20};
    fn = resolve(file, fn);
    if (fn.kind != ARRAY) return load_single(&l, fn, m, n, 0);

    // Share common calculations of components with a common domain.
    // Other arrays keep independent domains and may mix function types.
    Obj dict[CHANNELS];
    bool calculators_only = true;
    Lexer s = elements(fn);
    for (int i = 0; i < n; ++i) {
        dict[i] = resolve(file, object(&s));
        if (dict[i].kind != DICT) return NULL;
        if (get(file, dict[i], "FunctionType").num != 4) calculators_only = false;
    }
    if (token(&s).kind != END) return NULL;
    if (calculators_only) {
        Function *shared = calculators(&l, dict, n, m, n);
        if (shared) return shared;
    }
    Function *f = mem_zero(1, sizeof *f);
    if (!f) return NULL;
    f->kind = COMPONENTS;
    f->inputs = m;
    f->outputs = n;
    f->children = mem_zero(n, sizeof *f->children);
    if (!f->children) {
        function_drop(f);
        return NULL;
    }
    for (int i = 0; i < n; ++i) {
        if (!child(&l, f, dict[i], 1, 0)) {
            function_drop(f);
            return NULL;
        }
    }
    return f;
}

Function *function_load_inputs(File *file, Obj fn, int inputs) { return function_load_n(file, fn, inputs, 3); }

Function *function_load(File *file, Obj fn) { return function_load_inputs(file, fn, 2); }

void function_drop(Function *f)
{
    if (!f) return;
#ifdef SHORT_CHAINS
    while (f->chains) {
        Chain *c = f->chains;
        f->chains = c->next;
        mem_free(c);
    }
#endif
    while (f->loops) {
        Loop *l = f->loops;
        f->loops = l->next;
        mem_free(l);
    }
    for (int i = 0; i < f->pieces; ++i) function_drop(f->children[i]);
    mem_free(f->children);
    mem_free(f->bounds);
    mem_free(f->encode);
    discard(&f->samples);
    mem_free(f->dynamic);
    mem_free(f->code);
    mem_free(f);
}

Registers *registers_new(const Function *f)
{
    if (!f || f->regs < 0 || f->scratch < 0) return NULL;
    size_t slots = (size_t)f->regs + f->scratch;
#ifdef SHORT_CHAINS
    if (f->wide) slots *= STRIP_BANKS;
#endif
    // Keep the native allocation budget. Store the displacement in the
    // byte just before the first full, vector-aligned register.
    enum { ALIGN = _Alignof(Registers) };
    _Static_assert(ALIGN <= 255, "register padding fits in a byte");
    if (!slots || slots > (SIZE_MAX - ALIGN) / sizeof(Registers)) return NULL;
    Byte *raw = mem_new(slots * sizeof(Registers) + ALIGN, 1);
    if (!raw) return NULL;
    size_t offset = ALIGN - (uintptr_t)raw % ALIGN;
    raw[offset - 1] = (Byte)offset;
    return (Registers *)(void *)(raw + offset);
}

void registers_drop(Registers *bank)
{
    Byte *p = (Byte *)bank;
    if (p) mem_free(p - p[-1]);
}
int function_cost(const Function *f) { return f ? f->count : 0; }

// Reduce in degrees before converting to radians. After reflection about 90
// degrees the next omitted term of the sine series is below 3e-18. Use
// exactly the same Horner evaluation for scalar, AVX2 and NEON batches.
#define SINE_KERNEL(name, type)                                                    \
    static inline type name(type angle)                                            \
    {                                                                              \
        type x = angle * 0.017453292519943295769236907684886;                      \
        type q = x * x;                                                            \
        type f = -1.0 / 121645100408832000.0 + q * (1.0 / 51090942171709440000.0); \
        f = 1.0 / 355687428096000.0 + q * f;                                       \
        f = -1.0 / 1307674368000.0 + q * f;                                        \
        f = 1.0 / 6227020800.0 + q * f;                                            \
        f = -1.0 / 39916800.0 + q * f;                                             \
        f = 1.0 / 362880.0 + q * f;                                                \
        f = -1.0 / 5040.0 + q * f;                                                 \
        f = 1.0 / 120.0 + q * f;                                                   \
        f = -1.0 / 6.0 + q * f;                                                    \
        return x * (1.0 + q * f);                                                  \
    }

SINE_KERNEL(sine_scalar, double)

// Preserve the quarter turn in cos even for huge arguments. The ordinary
// reduction is exact in degrees while the multiples of 360 fit the mantissa.
static inline double trig_scalar(double t, bool cosine)
{
    if (fabs(t) > 0x1p48) t = fmod(t, 360.);
    double v = t - floor(t / 360. + .5) * 360.;
    double u = fabs(v);
    double mag = u > 90 ? 180. - u : u;
    double angle = cosine ? 90. - u : signbit(v) ? -mag : mag;
    // Exact half values matter when followed by cvi, floor or a comparison.
    if (fabs(angle) == 30.) return copysign(.5, angle);
    return sine_scalar(angle);
}

#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
#include <immintrin.h>
typedef __m256d Angles;
#define ANGLES 4
SINE_KERNEL(sine_vector, Angles)
static inline bool trig_vector(Angles *out, Angles t, bool cosine)
{
    Angles sign = _mm256_set1_pd(-0.);
    if (_mm256_movemask_pd(_mm256_cmp_pd(_mm256_andnot_pd(sign, t), _mm256_set1_pd(0x1p48), _CMP_GT_OQ))) return false;
    Angles v = t - _mm256_floor_pd(t / 360. + .5) * 360.;
    Angles u = _mm256_andnot_pd(sign, v);
    Angles z = cosine ? _mm256_sub_pd(_mm256_set1_pd(90.), u)
                      : _mm256_xor_pd(_mm256_min_pd(u, 180. - u), _mm256_and_pd(sign, v));
    Angles half = _mm256_or_pd(_mm256_set1_pd(.5), _mm256_and_pd(sign, z));
    Angles special = _mm256_cmp_pd(_mm256_andnot_pd(sign, z), _mm256_set1_pd(30.), _CMP_EQ_OQ);
    *out = _mm256_blendv_pd(sine_vector(z), half, special);
    return true;
}
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
#include <arm_neon.h>
typedef float64x2_t Angles;
#define ANGLES 2
SINE_KERNEL(sine_vector, Angles)
static inline bool trig_vector(Angles *out, Angles t, bool cosine)
{
    if (vmaxnmvq_f64(vabsq_f64(t)) > 0x1p48) return false;
    Angles v = t - vrndmq_f64(t / 360. + .5) * 360.;
    Angles u = vabsq_f64(v);
    uint64x2_t sign = vdupq_n_u64(UINT64_C(1) << 63);
    uint64x2_t negative = vandq_u64(sign, vreinterpretq_u64_f64(v));
    uint64x2_t mag = vreinterpretq_u64_f64(vminq_f64(u, 180. - u));
    Angles z = cosine ? vsubq_f64(vdupq_n_f64(90.), u) : vreinterpretq_f64_u64(veorq_u64(mag, negative));
    Angles half = vbslq_f64(sign, z, vdupq_n_f64(.5));
    *out = vbslq_f64(vceqq_f64(vabsq_f64(z), vdupq_n_f64(30.)), half, sine_vector(z));
    return true;
}
#endif
#undef SINE_KERNEL

#ifdef ANGLES
// Write x = m * 2^e with 1/sqrt(2) <= m <= sqrt(2). The reduced
// argument t then has |t| < .172 and the remainder after t^21 in
// 2*atanh(t) is bounded by 2*.172^23/(23*(1-.172^2)) < 3e-19.
// Evaluate the two halves in parallel. Split ln(2) so e*high is exact.
typedef uint64_t WordLanes __attribute__((vector_size(sizeof(Angles))));
static inline bool log_vector(Angles *out, const double *src)
{
    WordLanes bits;
    memcpy(&bits, src, sizeof bits);
    WordLanes exponent = bits >> 52;
    // Leave subnormals, negative arguments, zero, infinities and
    // NaNs to the scalar library, including inactive branch arms.
    for (int i = 0; i < ANGLES; ++i)
        if (exponent[i] - 1 >= 2046) return false;
    WordLanes k = (bits + UINT64_C(0x95f619980c433)) >> 52;
    WordLanes mantissa = bits - (k << 52) + UINT64_C(0x3ff0000000000000);
    WordLanes encoded = k | UINT64_C(0x4330000000000000);
    Angles m, e;
    memcpy(&e, &encoded, sizeof e);
    memcpy(&m, &mantissa, sizeof m);
    e -= 0x1p52 + 1023.;
    Angles t = (m - 1.) / (m + 1.);
    Angles q = t * t, z = q * q;
    Angles a = 1. / 17. + z * (1. / 21.);
    Angles b = 1. / 15. + z * (1. / 19.);
    a = 1. / 13. + z * a;
    b = 1. / 11. + z * b;
    a = 1. / 9. + z * a;
    b = 1. / 7. + z * b;
    a = 1. / 5. + z * a;
    b = 1. / 3. + z * b;
    Angles tail = e * 1.90821492927058770002e-10 + (2 * t * q) * (b + q * a);
    *out = e * 0x1.62e42fee00000p-1 + (2 * t + tail);
    return true;
}
#endif

static void logarithms(double *restrict dst, const double *src, int count)
{
#ifdef ANGLES
    for (int i = 0; i < count; i += ANGLES) {
        Angles v;
        if (count - i >= ANGLES && log_vector(&v, src + i)) {
            memcpy(dst + i, &v, sizeof v);
            continue;
        }
        // Keep the result independent of lane grouping. Neither
        // a tail nor an invalid argument in a different branch
        // should change a positive normal input's rounding.
        double x[ANGLES];
        bool valid[ANGLES];
        for (int j = 0; j < ANGLES; ++j) {
            valid[j] = j < count - i && src[i + j] > 0 && isnormal(src[i + j]);
            x[j] = valid[j] ? src[i + j] : 1;
        }
        if (!log_vector(&v, x)) {
            for (int j = 0; j < ANGLES; ++j) v[j] = log(x[j]);
        }
        for (int j = 0; j < ANGLES && j < count - i; ++j) dst[i + j] = valid[j] ? v[j] : log(src[i + j]);
    }
#else
    for (int i = 0; i < count; ++i) dst[i] = log(src[i]);
#endif
}

#if defined(__aarch64__) && defined(__clang__) && defined(ANGLES)
// Keep the scalar fmod fallback out of the NEON loop so Clang can
// keep the Horner coefficients in registers across the entire run.
static inline __attribute__((always_inline)) int trig_inner(double *restrict dst, const double *src, int count,
                                                            bool cosine)
{
    int i = 0;
#pragma clang loop unroll_count(4)
    for (; i + ANGLES <= count; i += ANGLES) {
        Angles t = vld1q_f64(src + i);
        if (!trig_vector(&t, t, cosine)) break;
        vst1q_f64(dst + i, t);
    }
    return i;
}

static __attribute__((noinline)) int trig_run(double *restrict dst, const double *src, int count, bool cosine)
{ return cosine ? trig_inner(dst, src, count, true) : trig_inner(dst, src, count, false); }
#endif

static void trig(double *restrict dst, const double *src, int count, bool cosine)
{
    int i = 0;
#ifdef ANGLES
#if defined(__aarch64__) && defined(__clang__)
    if (count >= 4 * ANGLES) i = trig_run(dst, src, count, cosine);
#endif
    for (; i + ANGLES <= count; i += ANGLES) {
        Angles t;
        memcpy(&t, src + i, sizeof t);
        if (trig_vector(&t, t, cosine)) memcpy(dst + i, &t, sizeof t);
        else
            for (int j = 0; j < ANGLES; ++j) dst[i + j] = trig_scalar(src[i + j], cosine);
    }
#endif
    for (; i < count; ++i) dst[i] = trig_scalar(src[i], cosine);
}

#ifdef SHORT_CHAINS
#if defined(__AVX2__)
typedef uint16_t Shorts __attribute__((vector_size(32)));
static inline Shorts high(Shorts a, Shorts b) { return (Shorts)_mm256_mulhi_epi16((__m256i)a, (__m256i)b); }
static inline Shorts nearest(Shorts a, Shorts b) { return (Shorts)_mm256_mulhrs_epi16((__m256i)a, (__m256i)b); }
#else
typedef uint16x8_t Shorts;
static inline Shorts high(Shorts a, Shorts b)
{
    // Every product has at least one factor strictly above INT16_MIN,
    // so the doubled signed high multiply cannot saturate.
    int16x8_t x = vreinterpretq_s16_u16(a), y = vreinterpretq_s16_u16(b);
    return vreinterpretq_u16_s16(vshrq_n_s16(vqdmulhq_s16(x, y), 1));
}
static inline Shorts nearest(Shorts a, Shorts b)
{ return vreinterpretq_u16_s16(vqrdmulhq_s16(vreinterpretq_s16_u16(a), vreinterpretq_s16_u16(b))); }
#endif
enum { SHORTS = sizeof(Shorts) / sizeof(uint16_t), GROUPS = FUNC_LANES / SHORTS };

static inline Shorts splat(uint16_t x) { return (Shorts){0} + x; }

// Modulo a power of two every operation here preserves low bits.
// Leave the high bits unobserved until both results are stored.
static inline Shorts masked_word(Shorts x, Shorts y, Shorts k, Shorts bias, unsigned op)
{
    Shorts scale = op & SELF ? y : k;
#if defined(__aarch64__)
    if (op & EXCLUSIVE) return x ^ vmlaq_u16(bias, y, scale);
    return vmlaq_u16(x + bias, y, scale);
#else
    return op & EXCLUSIVE ? x ^ (y * scale + bias) : (x + bias) + y * scale;
#endif
}

// Dispatch once for four consecutive updates. Each choice of operands
// is constant within the vector loop. Interleave independent vectors
// so a multiply can start before the preceding one has finished.
static void mask_updates(const Chain *c, Shorts *restrict a, Shorts *restrict b, int n)
{
    enum { UNROLL = 4 };
    _Static_assert(GROUPS % UNROLL == 0, "room for tail vectors");
    while (n % UNROLL) {
        a[n] = b[n] = (Shorts){0};
        ++n;
    }
    for (int j = 0; j < c->count; j += 4) {
        const Update *p = c->update + j;
        Shorts *x = a, *y = b;
        Shorts k0 = splat(p[0].scale), b0 = splat(p[0].add);
        Shorts k1 = splat(p[1].scale), b1 = splat(p[1].add);
        Shorts k2 = splat(p[2].scale), b2 = splat(p[2].add);
        Shorts k3 = splat(p[3].scale), b3 = splat(p[3].add);
#define QUAD(i0, i1, i2, i3)                                    \
    case ((i0) + 4 * (i1) + 16 * (i2) + 64 * (i3)):             \
        for (int base = 0; base < n; base += UNROLL) {          \
            for (int i = base; i < base + UNROLL; ++i) {        \
                Shorts u = masked_word(x[i], y[i], k0, b0, i0); \
                Shorts v = masked_word(y[i], u, k1, b1, i1);    \
                x[i] = masked_word(u, v, k2, b2, i2);           \
                y[i] = masked_word(v, x[i], k3, b3, i3);        \
            }                                                   \
        }                                                       \
        break;
#define Q4(x, y, z) QUAD(x, y, z, 0) QUAD(x, y, z, 1) QUAD(x, y, z, 2) QUAD(x, y, z, 3)
#define FOUR(i0, i1) Q4(i0, i1, 0) Q4(i0, i1, 1) Q4(i0, i1, 2) Q4(i0, i1, 3)
#define SIXTEEN(i0) FOUR(i0, 0) FOUR(i0, 1) FOUR(i0, 2) FOUR(i0, 3)
        switch (p->dispatch) {
            SIXTEEN(0) SIXTEEN(1) SIXTEEN(2) SIXTEEN(3)
        }
#undef SIXTEEN
#undef FOUR
#undef Q4
#undef QUAD
    }
}

// A=v*v, B=u*k, t=low((A+B)/m), C=t*m. D=(A+B-C)/65536
// is an integer. With |u|,|v| <= 2m, |k| <= m, |add| <= m/2 and
// m <= 4096 the next state is bounded by (6/16+1/2+1/2)m < 2m.
// All products after doubling, and their rounded sums, fit.
static inline Shorts mixed_step(Shorts u, Shorts v, Shorts k, Shorts ki, Shorts add, Shorts m, Shorts inv)
{
    Shorts t = v * v * inv + u * ki;
#if defined(__aarch64__) && defined(__ARM_FEATURE_QRDMX)
    // Floor 2A/R and round 2B/R and -2C/R to nearest. B cannot
    // be a tie: k is odd and |u| < 16384. Thus the sum differs
    // from 2D by strictly between -2 and 1. Rounded halving gives D.
    int16x8_t z = vqdmulhq_s16((int16x8_t)v, (int16x8_t)v);
    z = vqrdmlahq_s16(z, (int16x8_t)u, (int16x8_t)k);
    z = vqrdmlshq_s16(z, (int16x8_t)t, (int16x8_t)m);
    return (Shorts)vrhaddq_s16(z, (int16x8_t)(add + add));
#else
    // Round 2A/R and 2B/R up at ties and subtract floor(2C/R).
    // The error relative to 2D lies strictly between -1 and 2.
    Shorts sum = nearest(v, v) + nearest(u, k);
#if defined(__AVX2__)
    Shorts z = sum - high(t, m + m);
    return (Shorts)_mm256_srai_epi16((__m256i)z, 1) + add;
#else
    int16x8_t corr = vqdmulhq_s16((int16x8_t)t, (int16x8_t)m);
    return (Shorts)vhsubq_s16((int16x8_t)sum, corr) + add;
#endif
#endif
}

// Keep each pair of coordinates in registers across the entire chain.
// The two vector files have 16 and 32 registers respectively. Leave
// room for the constants and products in flight. A partial block is
// zero-padded locally, with only live vectors read and written.
#if defined(__AVX2__)
enum { BLOCK = 4 };
#else
enum { BLOCK = 11 };
#endif
static inline void mixed_turn(Shorts *restrict x, const Shorts *restrict y, Shorts m, Shorts inv, const Update *r)
{
    Shorts k = splat(r->scale), ki = splat(r->scaled_inv), add = splat(r->add);
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 11
#endif
    for (int i = 0; i < BLOCK; ++i) x[i] = mixed_step(x[i], y[i], k, ki, add, m, inv);
}

static void mixed_updates(const Chain *c, Shorts *a, Shorts *b, int n, Shorts m, Shorts inv)
{
    for (int pos = 0; pos < n; pos += BLOCK) {
        Shorts x[BLOCK] = {0}, y[BLOCK] = {0};
        size_t bytes = (size_t)(n - pos < BLOCK ? n - pos : BLOCK) * sizeof(Shorts);
        memcpy(x, a + pos, bytes);
        memcpy(y, b + pos, bytes);
        int j = 0;
        for (; j + 1 < c->count; j += 2) {
            mixed_turn(x, y, m, inv, c->update + j);
            mixed_turn(y, x, m, inv, c->update + j + 1);
        }
        if (j < c->count) mixed_turn(x, y, m, inv, c->update + j);
        memcpy(a + pos, x, bytes);
        memcpy(b + pos, y, bytes);
    }
}

// Montgomery multiplication, R = 2^16. Signed high halves suffice:
// t = low(a*b/m) makes a*b - t*m exactly divisible by R. We may
// add any representative of the residue without normalizing each
// update. If |x|/m <= X and |y|/m <= Y, the next bound is at most
// X+1+max(Y^2,Y/2)/16 since m <= R/16. Starting both at 1 gives
// bounds 2.063, 2.266, 3.384, 3.982, 5.375, 6.787 (rounded up).
// Recenter after six updates. Rounding the reciprocal and then the
// product costs at most half a modulus each, so the bound is 1 again.
static void odd_updates(const Chain *c, Shorts *restrict a, Shorts *restrict b, int n)
{
    Shorts m = splat((uint16_t)c->modulus), inv = splat(c->inv);
    if (c->reduced) {
        mixed_updates(c, a, b, n, m, inv);
        return;
    }
    Shorts norm = splat((uint16_t)((32768 + c->modulus / 2) / c->modulus));
    int left = 6;
    for (int j = 0; j < c->count; ++j) {
        const Update *r = c->update + j;
        Shorts *x = j & 1 ? b : a, *y = j & 1 ? a : b;
        Shorts add = splat(r->add);
        if (r->square) {
            for (int i = 0; i < n; ++i) {
                Shorts v = y[i];
                x[i] += high(v, v) - high(v * v * inv, m) + add;
            }
        } else {
            Shorts k = splat(r->scale), ki = splat(r->scaled_inv);
            for (int i = 0; i < n; ++i) {
                Shorts v = y[i];
                x[i] += high(v, k) - high(v * ki, m) + add;
            }
        }
        if (!--left) {
            for (int i = 0; i < n; ++i) {
                a[i] -= nearest(a[i], norm) * m;
                b[i] -= nearest(b[i], norm) * m;
            }
            left = 6;
        }
    }
}

static uint32_t decoded(uint16_t bits, int m, int ri)
{
    int v = (bits ^ 32768) - 32768;
    return (uint32_t)((v * ri % m + m) % m);
}

// Keep signed representatives in (-m,m). For 0 <= z < 2^32,
// q = floor(z*ceil(2^32/m)/2^32) differs from z/m by less than
// one, so z-q*m is already in that interval. Its sign needs correcting
// only at the two outputs. Unsigned arithmetic gives the required low
// word even when a temporary represents a negative number.
#if defined(__AVX2__)
typedef uint32_t Words __attribute__((vector_size(sizeof(Shorts))));
#else
typedef uint32x4_t Words;
#endif
enum { WORD_LANES = sizeof(Words) / sizeof(uint32_t) };

static inline Words high_word(Words z, Words inv)
{
#if defined(__AVX2__)
    __m256i x = (__m256i)z, k = (__m256i)inv;
    __m256i even = _mm256_mul_epu32(x, k);
    __m256i odd = _mm256_mul_epu32(_mm256_srli_epi64(x, 32), k);
    return (Words)_mm256_blend_epi32(_mm256_srli_epi64(even, 32), odd, 0xaa);
#else
    uint64x2_t lo = vmull_u32(vget_low_u32(z), vget_low_u32(inv));
    uint64x2_t hi = vmull_high_u32(z, inv);
    return vuzp2q_u32(vreinterpretq_u32_u64(lo), vreinterpretq_u32_u64(hi));
#endif
}

static void word_updates(const Instruction *op, Registers *bank, int count)
{
    const Chain *c = op->imm.chain;
    unsigned m = c->modulus;
    Words mod = (Words){0} + m, inv = (Words){0} + (UINT32_MAX / m + 1);
    Words a[FUNC_LANES / WORD_LANES], b[FUNC_LANES / WORD_LANES];
    int n = (count + WORD_LANES - 1) / WORD_LANES;
    a[n - 1] = b[n - 1] = (Words){0};
    for (int i = 0; i < count; ++i) {
        a[i / WORD_LANES][i % WORD_LANES] = bank[op->a].data.u[i] % m;
        b[i / WORD_LANES][i % WORD_LANES] = bank[op->b].data.u[i] % m;
    }
    Words *x = a, *y = b;
    for (int j = 0; j < c->count; ++j) {
        const Update *p = c->update + j;
        // Lift the constant by multiples of m so z cannot be negative.
        // For squares, z <= m^2+m-1. For a centered coefficient k,
        // z <= (2m-1)*floor(m/2)+3m-2. Both fit for m <= 65535.
        int k = p->square ? 0 : p->scale;
        if (k > (int)m / 2) k -= (int)m;
        Words scale = (Words){0} + (unsigned)k;
        Words add = (Words){0} + (p->add + m * (1 + (unsigned)abs(k)));
        for (int i = 0; i < n; ++i) {
            Words z = x[i] + add + y[i] * (p->square ? y[i] : scale);
            x[i] = z - high_word(z, inv) * mod;
        }
        Words *tmp = x;
        x = y;
        y = tmp;
    }
    for (int i = 0; i < count; ++i) {
        uint32_t u = x[i / WORD_LANES][i % WORD_LANES];
        uint32_t v = y[i / WORD_LANES][i % WORD_LANES];
        bank[op->c].data.u[i] = u < m ? u : u + m;
        bank[op->d].data.u[i] = v < m ? v : v + m;
    }
}

static void chain_run(const Instruction *op, Registers *bank, int count, int stride)
{
    const Chain *c = op->imm.chain;
    if (!c->count) {
        // A whole affine packet is one map. Input coordinates can
        // still be full words. Keep both products wide until reduction.
        LinearPair p = c->before;
        for (int i = 0; i < count; ++i) {
            Registers *r = bank + (i / FUNC_LANES) * stride;
            int lane = i % FUNC_LANES;
            uint64_t x = r[op->a].data.u[lane], y = r[op->b].data.u[lane];
            r[op->c].data.u[lane] = (uint32_t)((p.a * x + p.b * y + p.c) % c->modulus);
            r[op->d].data.u[lane] = (uint32_t)((p.d * x + p.e * y + p.f) % c->modulus);
        }
        return;
    }
    if (c->arithmetic == WORDS) {
        word_updates(op, bank, count);
        return;
    }
    unsigned m = c->modulus;
    Shorts a[STRIP_BANKS * GROUPS], b[STRIP_BANKS * GROUPS];
    int n = (count + SHORTS - 1) / SHORTS;
    a[n - 1] = b[n - 1] = (Shorts){0};
    for (int i = 0; i < count; ++i) {
        Registers *r = bank + (i / FUNC_LANES) * stride;
        uint32_t x = r[op->a].data.u[i % FUNC_LANES], y = r[op->b].data.u[i % FUNC_LANES];
        if (c->reduced) {
            LinearPair p = c->before;
            unsigned u = x % m, v = y % m;
            x = p.a * u + p.b * v + p.c;
            y = p.d * u + p.e * v + p.f;
        }
        a[i / SHORTS][i % SHORTS] = m & 1 ? encoded(x, m) : (uint16_t)x;
        b[i / SHORTS][i % SHORTS] = m & 1 ? encoded(y, m) : (uint16_t)y;
    }
    if (m & 1) odd_updates(c, a, b, n);
    else mask_updates(c, a, b, n);
    Shorts *x = c->count & 1 ? b : a, *y = c->count & 1 ? a : b;
    // 1 - m*inv is a multiple of R, hence (1 - m*inv)/R = 1/R mod m.
    int ri = (1 - (int)m * c->inv) / 65536;
    for (int i = 0; i < count; ++i) {
        uint16_t u = x[i / SHORTS][i % SHORTS], v = y[i / SHORTS][i % SHORTS];
        unsigned s = m & 1 ? decoded(u, (int)m, ri) : u & (m - 1);
        unsigned t = m & 1 ? decoded(v, (int)m, ri) : v & (m - 1);
        if (c->reduced) {
            LinearPair p = c->after;
            s = (p.a * s + p.b * t + p.c) % m;
            t = p.e * t % m;
        }
        Registers *r = bank + (i / FUNC_LANES) * stride;
        r[op->c].data.u[i % FUNC_LANES] = s;
        r[op->d].data.u[i % FUNC_LANES] = t;
    }
}
#endif

static inline double clamp(double a, const double *limits)
{ return a < limits[0] ? limits[0] : a > limits[1] ? limits[1] : a; }

#define FLOAT_LOOP(expr)                                  \
    do {                                                  \
        for (int i = 0; i < count; ++i) d->f[i] = (expr); \
    } while (0)
#define UINT_LOOP(expr)                                   \
    do {                                                  \
        for (int i = 0; i < count; ++i) d->u[i] = (expr); \
    } while (0)
#define A a->f[i]
#define B b->f[i]
#define U a->u[i]
#define V b->u[i]

// All bit operations work on unsigned words, including right shifts.
// Convert the resulting bit pattern back to a mathematical signed value.
static double signed_word(uint32_t x) { return x <= INT32_MAX ? (double)x : (double)x - 4294967296.; }

// For 2^s < k < 2^(s+1), use ceil(2^(32+s)/k). The positive
// error after multiplication by x < 2^31 is below 1/2^(s+1), hence
// below 1/k. The floor is exact without a conditional correction.
static inline uint32_t quotient(uint32_t x, uint32_t inv, unsigned shift)
{ return (uint32_t)(((uint64_t)x * inv) >> 32) >> shift; }

static inline uint32_t residue(uint32_t x, uint32_t k, uint32_t inv, unsigned shift)
{ return x - quotient(x, inv, shift) * k; }

// floor(2^32/k) gives a quotient at most one too small. As k is at
// most INT32_MAX the unreduced remainder still fits in one word.
static inline uint32_t residue32(uint32_t x, uint32_t k, uint32_t inv)
{
    uint32_t r = x - (uint32_t)(((uint64_t)x * inv) >> 32) * k;
    return r >= k ? r - k : r;
}

static bool exact_integer(double x) { return fabs(x) < 0x1p53 && x == trunc(x); }

static bool integer(double x) { return x >= INT32_MIN && x <= INT32_MAX && x == trunc(x); }

static double ps_round(double x)
{
    double lo = floor(x);
    return x - lo >= 0.5 ? lo + 1 : lo;
}

static bool int_result(Code op, double x, double y, double *out)
{
    // A real register can carry integer products exactly through
    // 53 bits. Reject wider inputs before conversion, and retain
    // signed 32-bit semantics for the PostScript word operators.
    if (op == REM || op == UREM || op == IDIV) {
        if (!exact_integer(x) || !exact_integer(y) || !y) return false;
        int64_t a = (int64_t)x, b = (int64_t)y;
        *out = (double)(op == IDIV ? a / b : a % b);
        return true;
    }
    if (!integer(x) || !integer(y)) return false;
    int32_t a = (int32_t)x, b = (int32_t)y;
    uint32_t u = (uint32_t)a, v = (uint32_t)b;
    switch (op) {
    case UAND:
    case IAND: u &= v; break;
    case UOR:
    case IOR: u |= v; break;
    case UXOR:
    case IXOR: u ^= v; break;
    case NOT:
    case INOT: u = ~u; break;
    case SHIFT: u = b < -31 || b > 31 ? 0 : b < 0 ? u >> -b : u << b; break;
    default: return false;
    }
    *out = signed_word(u);
    return true;
}

static double ps_atan(double y, double x)
{
    double degrees = atan2(y, x) * (180. / 3.14159265358979323846);
    if (degrees < 0) degrees += 360;
    return degrees == 360 ? nextafter(360., 0.) : degrees;
}

// Some programs cannot be reduced to a fixed stack of references. For
// computed stack indices and divergent types, lower the same vocabulary
// to forward jumps and use a checked, tagged stack for each point.
struct Step {
    Code op;
    int target;
    double num;
};
typedef struct {
    Step *v;
    int n, cap;
} Sequence;

static int emit(Sequence *s, Step step)
{
    if (s->n == s->cap) {
        if (s->cap == MAX_EXPR) return -1;
        int n = s->cap ? 2 * s->cap : 64;
        Step *v = mem_resize(s->v, (size_t)n, sizeof *v);
        if (!v) return -1;
        s->v = v;
        s->cap = n;
    }
    s->v[s->n] = step;
    return s->n++;
}

static bool branch_program(Sequence *s, Lexer *lex, int depth)
{
    if (depth > 48) return false;
    for (;;) {
        Obj v = token(lex);
        if (v.kind == RPROC) return true;
        if (v.kind == PROC) {
            int cond = emit(s, (Step){.op = JFALSE});
            if (cond < 0 || !branch_program(s, lex, depth + 1)) return false;
            Obj t = token(lex);
            if (t.kind == PROC) {
                int skip = emit(s, (Step){.op = JUMP});
                if (skip < 0) return false;
                s->v[cond].target = s->n;
                if (!branch_program(s, lex, depth + 1) || !word(token(lex), "ifelse")) return false;
                s->v[skip].target = s->n;
            } else {
                if (!word(t, "if")) return false;
                s->v[cond].target = s->n;
            }
        } else {
            Code op = v.kind == NUMBER ? NUM : lookup(v);
            if (op == BAD || emit(s, (Step){op, v.integer, v.num}) < 0) return false;
        }
    }
}

// Some programs keep several stack shapes between conditionals. Try
// to carry those shapes separately through the continuation, merging
// again at a common stack shape. All jumps are forward. Limit visits and
// nesting, and require a valid stack and compatible results on every
// reachable path. Otherwise retain the checked stack interpreter.
enum { PATH_DEPTH = 12 };
typedef struct {
    int test, value;
} Fact;
typedef struct {
    Fact fact[PATH_DEPTH];
    int visits;
} Branches;

// A checked instruction can be repeated under a narrower mask.
// Discard a guard factor only if it is the active mask or an
// enclosing conjunction, and compare the remaining predicates.
static int under_mask(const Expr *e, int id, int mask)
{
    if (id < 0) return id;
    for (int i = 0; mask >= 0 && i < PATH_DEPTH; ++i) {
        if (id == mask) return -1;
        if (e[id].op == BAND && e[id].a == mask) return e[id].b;
        if (e[mask].op != BAND) break;
        mask = e[mask].a;
    }
    return id;
}

// Only prune a branch when its predicate is the same expression as
// an enclosing one on all currently active lanes. Two inputs with
// equal bounds are still independent.
static bool same_tree(const Expr *e, int a, int b, int mask, int *budget)
{
    if (a == b) return true;
    if (a < 0 || b < 0 || --*budget < 0) return false;
    const Expr *x = e + a, *y = e + b;
    if (x->op == INPUT || !same_op(x, y) || x->upper != y->upper || !same_tree(e, x->a, y->a, mask, budget) ||
        !same_tree(e, x->b, y->b, mask, budget))
        return false;
    if (x->c == y->c) return true;
    return same_tree(e, under_mask(e, x->c, mask), under_mask(e, y->c, mask), mask, budget);
}

static int known_value(const Compiler *c, const Branches *branches, int depth, int test)
{
    int budget = 32;
    for (int j = depth - 1; j >= 0; --j) {
        Fact f = branches->fact[j];
        if (same_tree(c->e, test, f.test, c->guard, &budget)) return f.value;
    }
    return -1;
}

// The structured forward jumps know the first point after an if
// or ifelse. A nested arm is always a whole block. In particular
// never merge a path that jumped ahead with one still in its body.
static int next_step(const Step *code, int pc)
{
    if (code[pc].op == JUMP) return code[pc].target;
    if (code[pc].op != JFALSE) return pc + 1;
    int join = code[pc].target;
    return code[join - 1].op == JUMP ? code[join - 1].target : join;
}

typedef struct {
    Stack stack;
    Fact fact;
    int test, start, guard;
} Arm;

static bool paths(Compiler *c, const Step *code, int pc, int end, Stack *s, Branches *branches, int depth);

static bool stack_count(const Expr *v)
{ return v->upper != NO_BOUND || (v->op == NUM && !v->boolean && integer(v->num)); }

// Advance each arm to a common stack height and compatible types.
// Keep a literal count separate from another possible stack count
// until consumed. Joining it with an unbounded real loses no width
// proof and lets later arithmetic establish a common range.
static int rejoin(Compiler *c, const Step *code, int pos, int end, Stack *out, Branches *branches, int depth, Arm *arm,
                  int n)
{
    int outer = c->guard;
    for (int j = 0; j < n; ++j) {
        int test = arm[j].test;
        arm[j].guard = outer < 0 ? test : binary(c, UAND, outer, test);
        if (arm[j].guard < 0) return -1;
    }
    while (pos <= end) {
        bool compatible = true;
        for (int j = 0; j < n; ++j) {
            Arm *p = arm + j;
            branches->fact[depth] = p->fact;
            c->guard = p->guard;
            if (!paths(c, code, p->start, pos, &p->stack, branches, depth + 1)) return -1;
            p->start = pos;
            if (p->stack.n != arm->stack.n) compatible = false;
            for (int k = 0; j && compatible && k < p->stack.n; ++k) {
                int a = arm->stack.v[k], b = p->stack.v[k];
                if (a == b) continue;
                const Expr *x = c->e + a, *y = c->e + b;
                if (x->boolean != y->boolean ||
                    (pos < end && (x->op == NUM || y->op == NUM) && stack_count(x) && stack_count(y)))
                    compatible = false;
            }
        }
        c->guard = outer;
        if (compatible) {
            *out = arm->stack;
            for (int j = 1; j < n; ++j)
                if (!merge_stack(c, out, arm[j].test, &arm[j].stack, out)) return -1;
            return pos;
        }
        if (pos == end) return -1;
        pos = next_step(code, pos);
    }
    return -1;
}

static bool paths(Compiler *c, const Step *code, int pc, int end, Stack *s, Branches *branches, int depth)
{
    while (pc < end) {
        if (--branches->visits < 0) return false;
        Step op = code[pc++];
        if (op.op == JUMP) {
            pc = op.target;
            continue;
        }
        if (op.op == NUM) {
            if (!push(s, scalar(c, op.num, false))) return false;
            continue;
        }
        if (op.op == COPY && s->n && c->e[s->v[s->n - 1]].op != NUM) {
            // An integer count can also determine which later branches
            // restore a common height. Specialize the continuation over
            // its proved range. Share the same path and visit limits.
            int width = s->v[s->n - 1], base = 0;
            Expr x = c->e[width];
            if (depth == PATH_DEPTH || x.upper >= (unsigned)s->n) return false;
            if (x.op == UADDC) {
                width = x.a;
                base = (int)x.num;
            }
            uint32_t limit = c->e[width].upper;
            if (limit >= 8) return false;
            Arm choices[8];
            for (int k = 0; k <= (int)limit; ++k) {
                int test = binary(c, EQ, width, scalar(c, k, false));
                int count = scalar(c, k + base, false);
                if (count < 0 || test < 0) return false;
                choices[k] = (Arm){*s, {width, k}, test, pc, 0};
                choices[k].stack.v[s->n - 1] = count;
                if (!operator_(c, &choices[k].stack, COPY)) return false;
            }
            pc = rejoin(c, code, pc, end, s, branches, depth, choices, (int)limit + 1);
            if (pc < 0) return false;
            continue;
        }
        if (op.op != JFALSE) {
            if (!operator_(c, s, op.op)) return false;
            if (s->n && c->e[s->v[s->n - 1]].upper != NO_BOUND) {
                int k = known_value(c, branches, depth, s->v[s->n - 1]);
                if (k >= 0) {
                    int id = scalar(c, k, false);
                    if (id < 0) return false;
                    s->v[s->n - 1] = id;
                }
            }
            continue;
        }
        int test = pop(s);
        if (test < 0 || !c->e[test].boolean) return false;
        int known = c->e[test].op == NUM ? c->e[test].num != 0 : known_value(c, branches, depth, test);
        if (known >= 0) {
            if (!known) pc = op.target;
            continue;
        }
        if (depth == PATH_DEPTH) return false;
        int inv = node(c, expression(NOT, test, -1, -1, 0, NO_BOUND, true));
        if (inv < 0) return false;
        Arm pair[2] = {{*s, {test, false}, inv, op.target, 0}, {*s, {test, true}, test, pc, 0}};
        pc = rejoin(c, code, next_step(code, pc - 1), end, s, branches, depth, pair, 2);
        if (pc < 0) return false;
    }
    return pc == end;
}

static bool compile_paths(Function *f, const Sequence *seq, int count)
{
    Function *trial = mem_new(1, sizeof *trial);
    if (!trial) return false;
    *trial = *f;
    Compiler c = {.inputs = f->inputs, .domain = f->domain, .limit = MAX_EXPR, .guard = -1};
    Branches branches = {.visits = 8 * seq->n};
    Expr input = expression(INPUT, -1, -1, -1, 0, NO_BOUND, false);
    Stack outputs = {0};
    bool ok = true;
    for (int i = 0; i < f->inputs; ++i) ok = ok && node(&c, input) == i;
    for (int i = 0; ok && i < count; ++i) {
        int end = i + 1 == count ? seq->n : f->out[i + 1];
        Stack s = {.n = f->inputs};
        for (int j = 0; j < s.n; ++j) s.v[j] = j;
        ok = paths(&c, seq->v, f->out[i], end, &s, &branches, 0) && s.n == f->outputs / count;
        for (int j = 0; ok && j < s.n; ++j) ok = push(&outputs, s.v[j]);
    }
    if (ok) ok = schedule(&c, &outputs, trial);
    mem_free(c.e);
    if (!ok) {
        function_drop(trial);
        return false;
    }
    *f = *trial;
    mem_free(trial);
    return true;
}

static bool dynamic_program(Function *f, const Bytes *code, int count)
{
    Sequence seq = {0};
    for (int i = 0; i < count; ++i) {
        Lexer lex = lexer(code[i]);
        f->out[i] = seq.n;
        if (token(&lex).kind != PROC || !branch_program(&seq, &lex, 0) || token(&lex).kind != END) {
            mem_free(seq.v);
            return false;
        }
    }
    if (compile_paths(f, &seq, count)) {
        mem_free(seq.v);
        return true;
    }
    f->dynamic = seq.v;
    f->programs = count;
    f->kind = DYNAMIC;
    f->regs = f->inputs;
    f->count = seq.n;
    return true;
}

static bool apply(Code op, Value a, Value b, Value *out)
{
    double x = a.n, y = b.n, z;
    Type type = REAL_VALUE;
    if (op == EQ || op == NE) {
        bool equal = (a.type == BOOL_VALUE) == (b.type == BOOL_VALUE) && x == y;
        *out = (Value){equal == (op == EQ), BOOL_VALUE};
        return true;
    }
    if (a.type == BOOL_VALUE || b.type == BOOL_VALUE) {
        if (a.type != b.type) return false;
        if (op == NOT) z = !x;
        else if (op == UAND) z = x && y;
        else if (op == UOR) z = x || y;
        else if (op == UXOR) z = x != y;
        else return false;
        *out = (Value){z, BOOL_VALUE};
        return true;
    }

    switch (op) {
    case ADD:
    case SUB:
    case MUL:
        z = op == ADD ? x + y : op == SUB ? x - y : x * y;
        if (a.type == INT_VALUE && b.type == INT_VALUE && exact_integer(z)) type = INT_VALUE;
        break;
    case DIV:
        if (y == 0) return false;
        z = x / y;
        break;
    case POWER: z = pow(x, y); break;
    case ATAN: z = ps_atan(x, y); break;
    case IDIV:
    case UREM:
    case UAND:
    case UOR:
    case UXOR:
    case NOT:
    case SHIFT:
        if (a.type != INT_VALUE || b.type != INT_VALUE || !int_result(op, x, y, &z)) return false;
        type = INT_VALUE;
        break;
    case NEG:
    case ABS:
        z = op == NEG ? -x : fabs(x);
        if (a.type == INT_VALUE && exact_integer(z)) type = INT_VALUE;
        break;
    case CEIL:
        z = ceil(x);
        type = a.type;
        break;
    case FLOOR:
        z = floor(x);
        type = a.type;
        break;
    case ROUND:
        z = ps_round(x);
        type = a.type;
        break;
    case TRUNC:
        z = trunc(x);
        type = a.type;
        break;
    case SQRT: z = sqrt(x); break;
    case LN: z = log(x); break;
    case LOG10: z = log10(x); break;
    case SIN:
    case COS: z = trig_scalar(x, op == COS); break;
    case TO_UINT:
        z = trunc(x);
        if (!integer(z)) return false;
        type = INT_VALUE;
        break;
    case TO_REAL: z = x; break;
    case LT:
        z = x < y;
        type = BOOL_VALUE;
        break;
    case LE:
        z = x <= y;
        type = BOOL_VALUE;
        break;
    case GT:
        z = x > y;
        type = BOOL_VALUE;
        break;
    case GE:
        z = x >= y;
        type = BOOL_VALUE;
        break;
    default: return false;
    }
    if (!isfinite(z)) return false;
    *out = (Value){type == INT_VALUE && z == 0 ? 0 : z, type};
    return true;
}

static bool interpret(const Function *f, Registers *bank, int lane, double *out)
{
    Value stack[STACK_LIMIT];
    const Step *code = f->dynamic;
    int m = f->outputs / f->programs;
    for (int part = 0; part < f->programs; ++part) {
        int n = f->inputs;
        for (int k = 0; k < n; ++k) stack[k] = (Value){bank[k].data.f[lane], REAL_VALUE};
        int pc = f->out[part], end = part + 1 == f->programs ? f->count : f->out[part + 1];
        while (pc < end) {
            Step s = code[pc++];
            Code op = s.op;
            if (op == JUMP) {
                pc = s.target;
                continue;
            }
            if (op == NUM || op == TRUE_ || op == FALSE_) {
                if (n == STACK_LIMIT) return false;
                stack[n++] = op == NUM ? (Value){s.num, s.target && integer(s.num) ? INT_VALUE : REAL_VALUE}
                                       : (Value){op == TRUE_, BOOL_VALUE};
                continue;
            }
            if (!n) return false;
            Value b = stack[n - 1];
            switch (op) {
            case DUP:
                if (n == STACK_LIMIT) return false;
                stack[n++] = b;
                break;
            case EXCH:
                if (n < 2) return false;
                stack[n - 1] = stack[n - 2];
                stack[n - 2] = b;
                break;
            case POP: --n; break;
            case COPY:
            case INDEX: {
                --n;
                if (b.type != INT_VALUE || b.n < 0 || b.n > n) return false;
                int k = (int)b.n;
                if (op == INDEX) {
                    if (k == n) return false;
                    stack[n] = stack[n - k - 1];
                    ++n;
                } else {
                    if (k > STACK_LIMIT - n) return false;
                    memcpy(stack + n, stack + n - k, (size_t)k * sizeof(Value));
                    n += k;
                }
                break;
            }
            case ROLL: {
                if (n < 2 || b.type != INT_VALUE || stack[n - 2].type != INT_VALUE) return false;
                n -= 2;
                if (stack[n].n < 0 || stack[n].n > n) return false;
                int k = (int)stack[n].n;
                if (k < 2) break;
                int j = ((int)((int64_t)b.n % k) + k) % k;
                Value tmp[STACK_LIMIT];
                memcpy(tmp, stack + n - k, (size_t)k * sizeof(Value));
                for (int h = 0; h < k; ++h) stack[n - k + (h + j) % k] = tmp[h];
                break;
            }
            case JFALSE:
                if (b.type != BOOL_VALUE) return false;
                --n;
                if (!b.n) pc = s.target;
                break;
            default:
                n -= !one_operand(op);
                if (n < 1 || !apply(op, stack[n - 1], b, stack + n - 1)) return false;
            }
        }
        if (n != m) return false;
        for (int k = 0; k < m; ++k) {
            if (stack[k].type == BOOL_VALUE) return false;
            int channel = part * m + k;
            out[channel] = clamp(stack[k].n, f->range + 2 * channel);
        }
    }
    return true;
}

static bool run(const Instruction *code, int length, Registers *bank, int count, Registers *scratch);

#ifdef ANGLES
// A common two-variable iteration is a pair of quadratic forms:
//   (x,y) <- (a + (x^2-y^2), b + k*x*y)   while x^2+y^2 < limit
// The difference, either factor, or both may take absolute values.
// Match expressions, not instruction order. Require all state updates
// to use the same test and to keep the previous state on failure.
// A separate integer counter may advance on that predicate alone.
typedef struct {
    int parameter;
    double literal;
} Bias;

typedef struct {
    int x, y, r, t;
    Bias a, b;
    bool ax, ay, fold, square;
    double k, step;
    int replace, prefix, predicate;
    unsigned needs;
    double target;
} Quadratic;

static const Instruction *source(const Loop *l, int v)
{ return v >= PARAMS && v - PARAMS < l->width ? l->body + (v - PARAMS) : NULL; }

static bool invariant(const Loop *l, int v) { return v >= 0 && v < l->n && l->arg[v].result < 0; }

// A shift may come from an unchanged input, from a literal, or
// be absent. Adding negative zero preserves the sign of either zero.
static int summand(const Loop *l, int v, Bias *bias)
{
    const Instruction *s = source(l, v);
    if (!s) return -1;
    if (s->op == ADD) {
        if (invariant(l, s->a)) {
            *bias = (Bias){s->a, 0};
            return s->b;
        }
        if (invariant(l, s->b)) {
            *bias = (Bias){s->b, 0};
            return s->a;
        }
        return -1;
    }
    if (s->op == ADDC) {
        *bias = (Bias){-1, s->imm.num};
        return s->a;
    }
    *bias = (Bias){-1, -0.};
    return v;
}

static bool same_bias(const Loop *l, Bias a, const Loop *r, Bias b)
{
    if (a.parameter < 0 || b.parameter < 0)
        return a.parameter == b.parameter && !memcmp(&a.literal, &b.literal, sizeof(double));
    return l->arg[a.parameter].from == r->arg[b.parameter].from;
}

static const double *bias_values(const Loop *l, const Registers *bank, Bias b, double *tmp, int count)
{
    if (b.parameter >= 0) return bank[l->arg[b.parameter].from].data.f;
    for (int i = 0; i < count; ++i) tmp[i] = b.literal;
    return tmp;
}

static int unfold(const Loop *l, int v, bool *absolute)
{
    const Instruction *s = source(l, v);
    *absolute = s && s->op == ABS;
    return *absolute ? s->a : v;
}

static int square_of(const Loop *l, int v)
{
    const Instruction *s = source(l, v);
    return s && s->op == MUL && s->a == s->b ? s->a : -1;
}

static bool quadratic(const Loop *l, Quadratic *q)
{
    *q = (Quadratic){.x = -1, .y = -1, .t = -1, .replace = -1};
    int guard = -1, u = -1, v = -1, p = -1, r = -1;
    bool magnitude = false;
    for (int j = 0; j < l->width; ++j) {
        switch (l->body[j].op) {
        case ADD:
        case SUB:
        case MUL:
        case MULC:
        case ADDC:
        case ABS:
        case NUM:
        case NEG:
        case DIV:
        case DIVC:
        case SQRT:
        case FLOOR:
        case CEIL:
        case SIN:
        case COS:
        case ROUND:
        case TRUNC:
        case BAND:
        case BOR:
        case BXOR:
        case EQ:
        case NE:
        case GT:
        case GE:
        case LE:
        case NOT:
        case LT:
        case CHOOSE:
        case SCALED_MUL: break;
        default: return false;
        }
    }
    for (int j = 0; j < l->n; ++j) {
        const Parameter *a = l->arg + j;
        if (a->result < 0) continue;
        const Instruction *s = l->body + a->result;
        if (s->op != CHOOSE || (guard >= 0 && guard != s->c)) return false;
        guard = s->c;
        if (s->b != j) {
            const Instruction *change = source(l, s->b);
            if (q->replace >= 0 || a->counter || !change || change->op != CHOOSE || change->b != j) return false;
            const Instruction *target = source(l, change->a);
            if (!target || target->op != NUM || !isfinite(target->imm.num)) return false;
            q->target = target->imm.num;
            q->replace = j;
            q->predicate = change->c;
            q->prefix = s->b - PARAMS;
        }
        if (a->counter) {
            const Instruction *inc = source(l, s->a);
            if (q->t >= 0 || !inc || inc->op != ADDC || inc->a != j || !(inc->imm.num > 0)) return false;
            q->t = j;
            q->step = inc->imm.num;
            continue;
        }
        Bias base;
        int term = summand(l, s->a, &base);
        if (term < 0) return false;
        bool fold;
        const Instruction *op = source(l, unfold(l, term, &fold));
        if (!op) return false;
        if (op->op == SUB) {
            q->x = j;
            q->a = base;
            q->fold = fold;
            u = op->a;
            v = op->b;
        } else {
            magnitude = fold;
            q->y = j;
            q->b = base;
            if (op->op == MULC) {
                q->k = op->imm.num;
                op = source(l, op->a);
                if (!op || op->op != MUL) return false;
            } else if (op->op == MUL) q->k = 1;
            else if (op->op == SCALED_MUL) {
                q->k = op->imm.num;
            } else return false;
            p = op->a;
            r = op->b;
        }
    }
    if (q->x < 0 || q->y < 0 || !isfinite(q->k)) return false;
    int x = q->replace == q->x ? q->prefix + PARAMS : q->x;
    int y = q->replace == q->y ? q->prefix + PARAMS : q->y;
    if (square_of(l, u) != x || square_of(l, v) != y) return false;
    if (q->replace >= 0) {
        // The condition must depend only on coordinates and invariants.
        // counter() already excludes a use of the clock in other nodes.
        if (q->predicate < PARAMS) q->needs |= 1u << q->predicate;
        for (int i = 0; i < q->prefix; ++i) {
            const Instruction *s = l->body + i;
            if (s->a < PARAMS) q->needs |= 1u << s->a;
            if (s->b < PARAMS) q->needs |= 1u << s->b;
            if (s->c < PARAMS) q->needs |= 1u << s->c;
        }
        q->needs &= ~((1u << q->x) | (1u << q->y));
        if (q->t >= 0 && (q->needs & (1u << q->t))) return false;
    }
    bool ap, ar;
    p = unfold(l, p, &ap);
    r = unfold(l, r, &ar);
    if (p == x && r == y) {
        q->ax = ap;
        q->ay = ar;
    } else if (p == y && r == x) {
        q->ax = ar;
        q->ay = ap;
    } else return false;
    if (magnitude) {
        q->ax = q->ay = true;
        q->k = fabs(q->k);
    }
    const Instruction *cmp = source(l, guard);
    if (!cmp) return false;
    if (cmp->op == BAND && q->replace < 0) {
        // The intersection of two equal absolute-value bounds is
        // a ball in the infinity norm. Preserve both strict tests.
        const Instruction *a = source(l, cmp->a), *b = source(l, cmp->b);
        if (!a || !b || a->op != LT || b->op != LT || a->b != b->b || !invariant(l, a->b)) return false;
        int i = unfold(l, a->a, &ap), j = unfold(l, b->a, &ar);
        if (!ap || !ar || !((i == x && j == y) || (i == y && j == x))) return false;
        q->square = true;
        q->r = a->b;
    } else {
        if (cmp->op != LT || !invariant(l, cmp->b)) return false;
        q->r = cmp->b;
        const Instruction *sum = source(l, cmp->a);
        if (!sum || sum->op != ADD || !((sum->a == u && sum->b == v) || (sum->a == v && sum->b == u))) return false;
    }
    for (int j = 0; j < l->n; ++j)
        if (l->arg[j].result >= 0 && j != q->x && j != q->y && j != q->t) return false;
    return true;
}

#if defined(__aarch64__)
__attribute__((always_inline))
#endif
static inline bool forward(const Quadratic *q, double *x, double *y, double a, double b, double limit)
{
    double u = *x, v = *y, xx = u * u, yy = v * v;
    if (!(q->square ? fabs(u) < limit && fabs(v) < limit : xx + yy < limit)) return false;
    if (q->ax) u = fabs(u);
    if (q->ay) v = fabs(v);
    double p = (u * v) * q->k;
    *x = a + (q->fold ? fabs(xx - yy) : xx - yy);
    *y = b + p;
    return true;
}

// Independent orbits cover the latency of successive dependent products.
// NEON has space for five sets of coordinates and biases plus temporaries.
#if defined(__aarch64__)
enum { ORBIT_VECTORS = 5 };
#else
enum { ORBIT_VECTORS = 2 };
#endif
enum { WIDTH = ORBIT_VECTORS * ANGLES, PADDED = (FUNC_LANES + WIDTH - 1) / WIDTH * WIDTH };
typedef struct {
    double x[PADDED], y[PADDED], a[PADDED], b[PADDED];
    double sx[FUNC_LANES], sy[FUNC_LANES], limit[FUNC_LANES];
    int lane[FUNC_LANES], end[FUNC_LANES];
} Orbits;

static inline Angles mask_sign(Angles x, bool absolute)
{
#if defined(__AVX2__)
    return _mm256_andnot_pd(_mm256_set1_pd(absolute ? -0. : 0.), x);
#else
    uint64x2_t sign = vdupq_n_u64((uint64_t)absolute << 63);
    return vreinterpretq_f64_u64(vbicq_u64(vreinterpretq_u64_f64(x), sign));
#endif
}

// Speculate only pure floating operations. Remember the maximum radius
// visited by each lane, including any escape before a later overflow.
// If a lane crossed the boundary, replay it from the block entry to
// recover its exact first failed predicate.
static inline Angles max_radius(Angles peak, Angles v)
{
#if defined(__AVX2__)
    return _mm256_max_pd(v, peak);
#else
    return vmaxnmq_f64(v, peak);
#endif
}

static inline __attribute__((always_inline)) void orbit_steps(const Quadratic *q, Angles *x, Angles *y, const Angles *a,
                                                              const Angles *b, Angles *radius, int n, bool outward,
                                                              bool ax, bool ay, bool fold)
{
    for (int j = 0; j < n; ++j) {
        for (int k = 0; k < ORBIT_VECTORS; ++k) {
            Angles u = x[k], v = y[k], xx = u * u, yy = v * v;
            if (!outward) {
                Angles norm = xx + yy;
                if (q->square) norm = max_radius(mask_sign(u, true), mask_sign(v, true));
                radius[k] = max_radius(radius[k], norm);
            }
            u = mask_sign(u, ax);
            v = mask_sign(v, ay);
            Angles p = (u * v) * q->k;
#if defined(__aarch64__)
            if (__builtin_constant_p(fold) && fold) x[k] = a[k] + vabdq_f64(xx, yy);
            else
#endif
                x[k] = a[k] + mask_sign(xx - yy, fold);
            y[k] = b[k] + p;
        }
    }
}

#if defined(__aarch64__)
// When a component enters the next iteration only as a square and
// an absolute value, carry its magnitude. Absolute difference can
// then form |b + p| as |b - (-p)| in one instruction. Keep the last
// update signed so callers get exactly the original coordinates.
static inline __attribute__((always_inline)) void magnitude_steps(const Quadratic *q, Angles *x, Angles *y,
                                                                  const Angles *a, const Angles *b, int n, bool ax)
{
    for (int k = 0; k < ORBIT_VECTORS; ++k) {
        if (ax) x[k] = vabsq_f64(x[k]);
        y[k] = vabsq_f64(y[k]);
    }
    for (int j = 1; j < n; ++j) {
        for (int k = 0; k < ORBIT_VECTORS; ++k) {
            Angles u = x[k], v = y[k];
            Angles p = (u * v) * (-q->k);
            Angles d = u * u - v * v;
            x[k] = ax ? vabdq_f64(d, -a[k]) : a[k] + d;
            y[k] = vabdq_f64(b[k], p);
        }
    }
    for (int k = 0; k < ORBIT_VECTORS; ++k) {
        Angles u = x[k], v = y[k];
        x[k] = a[k] + (u * u - v * v);
        y[k] = b[k] + (u * v) * q->k;
    }
}
#endif

static inline void advance(const Quadratic *q, Orbits *o, int pos, int n, double *x1, double *y1, double *peak,
                           bool outward)
{
    Angles x[ORBIT_VECTORS], y[ORBIT_VECTORS], a[ORBIT_VECTORS], b[ORBIT_VECTORS], radius[ORBIT_VECTORS] = {0};
    memcpy(x, o->x + pos, sizeof x);
    memcpy(y, o->y + pos, sizeof y);
    memcpy(a, o->a + pos, sizeof a);
    memcpy(b, o->b + pos, sizeof b);
#if defined(__aarch64__)
    // Once escape is one-way there is no radius reduction inside the
    // loop. Hoist the common sign choices out of the dependency chains.
    if (outward && !q->ax && !q->ay) {
        if (q->fold) orbit_steps(q, x, y, a, b, radius, n, true, false, false, true);
        else orbit_steps(q, x, y, a, b, radius, n, true, false, false, false);
    } else if (outward && q->ay && !q->fold) {
        if (q->ax) magnitude_steps(q, x, y, a, b, n, true);
        else magnitude_steps(q, x, y, a, b, n, false);
    } else
#endif
        orbit_steps(q, x, y, a, b, radius, n, outward, q->ax, q->ay, q->fold);
    memcpy(x1, x, sizeof x);
    memcpy(y1, y, sizeof y);
    if (outward)
        for (int k = 0; k < ORBIT_VECTORS; ++k) {
            if (q->square) radius[k] = max_radius(mask_sign(x[k], true), mask_sign(y[k], true));
            else radius[k] = x[k] * x[k] + y[k] * y[k];
        }
    memcpy(peak, radius, sizeof radius);
}

// One common break condition compares a harmonic or a product of two
// harmonics against a constant. For a neighborhood of radius d, bound
// the variation with |sin'(t)|, |cos'(t)| <= pi/180 in degrees.
// Accept only affine scales whose reduced angles are well conditioned.
typedef struct {
    int count;
    bool y[2], cosine[2];
    double scale[2], level;
    bool below, inclusive;
} Harmonics;

static bool harmonics(const Loop *l, const Quadratic *q, Harmonics *h)
{
    const Instruction *cmp = source(l, q->predicate);
    if (!cmp || cmp->op < LT || cmp->op > GE) return false;
    const Instruction *val = source(l, cmp->a), *lim = source(l, cmp->b);
    if (!val || !lim || lim->op != NUM || !(fabs(lim->imm.num) <= 1)) return false;
    h->below = cmp->op == LT || cmp->op == LE;
    h->inclusive = cmp->op == GE || cmp->op == LE;
    h->level = lim->imm.num;
    h->count = val->op == MUL ? 2 : 1;
    for (int i = 0; i < h->count; ++i) {
        const Instruction *s = h->count == 1 ? val : source(l, i ? val->b : val->a);
        if (!s || (s->op != SIN && s->op != COS)) return false;
        int coord = s->a;
        const Instruction *m = source(l, coord);
        if (m && m->op != MULC) return false;
        h->cosine[i] = s->op == COS;
        h->scale[i] = m ? m->imm.num : 1.;
        if (!(fabs(h->scale[i]) <= 0x1p24)) return false;
        if (m) coord = m->a;
        if (coord != q->x && coord != q->y) return false;
        h->y[i] = coord == q->y;
    }
    return true;
}

static bool misses(const Harmonics *h, double x, double y, double radius)
{
    double v = 1, err = 0;
    for (int i = 0; i < h->count; ++i) {
        double f = h->scale[i];
        v *= trig_scalar((h->y[i] ? y : x) * f, h->cosine[i]);
        // |angle| <= 2^26 degrees. The slack covers rounding the
        // products and degree reduction, the polynomial and the test.
        err += .018 * fabs(f) * radius + 0x1p-22;
    }
    return h->below ? v - h->level > err : h->level - v > err;
}

// Prove that a whole cycle of disks stays inside every guard. For a
// center z and displacement of norm <= d, squaring changes the image
// by at most d*(2*|z|+d). Absolute values cannot increase that bound.
// Each step also allows 2^-40 absolute error for IEEE rounding in both
// images (input norm <= 4, biases <= 8 and |coefficient| <= 4).
// The proof only licenses skipping if the coordinates are dead except
// for the final predicate. A nearby return alone never counts as one.
static bool trapped(const Quadratic *q, const Harmonics *h, double x, double y, double a, double b, double r,
                    double gap, int period)
{
    if (r > 16 || fabs(a) > 8 || fabs(b) > 8 || fabs(q->k) > 4) return false;
    double d = 0x1p-20, factor = fmax(1., fabs(q->k) * .5);
    for (int i = 0; i < period; ++i) {
        double mag = sqrt(x * x + y * y), full = mag + d + 0x1p-40;
        if (!(full * full < r) || !misses(h, x, y, d)) return false;
        d = d * (2 * mag + d) * factor + 0x1p-40;
        if (d > .125 || !forward(q, &x, &y, a, b, r)) return false;
    }
    return d + gap + 0x1p-40 < 0x1p-20;
}

// Prove invariance of a disk under a short composition. Keep the
// linear part as a matrix: successive derivatives can contract even
// when their individual norms exceed one. For a displacement u the
// nonlinear remainder is bounded by max(1,|k|/2)*|u|^2. The norm of
// the derivative is bounded by twice that factor times |center|.
// Each step maps the initial disk through J*M, accumulating a ball
// for the old remainder, second order terms and roundoff. Absolute
// values must keep a fixed branch on the whole disk. A successful
// check includes all intermediate guards and the return containment.
static bool short_return(const Quadratic *q, const Harmonics *h, double x, double y, double a, double b, double r,
                         double start)
{
    if (r > 16 || fabs(a) > 8 || fabs(b) > 8 || fabs(q->k) > 4) return false;
    double m00 = 1, m01 = 0, m10 = 0, m11 = 1, err = 0;
    double factor = fmax(1., fabs(q->k) * .5);
    const double tol = 0x1p-38;
    double d = start;
    double x0 = x, y0 = y;
    for (int j = 0; j < 32; ++j) {
        double mag = sqrt(x * x + y * y), full = mag + d + tol;
        if (!(full * full < r) || (h && !misses(h, x, y, d))) return false;
        double u = fabs(x), v = fabs(y);
        if ((q->fold && fabs(u - v) <= 2 * d + tol) || (q->ax && u <= d + tol) || (q->ay && v <= d + tol)) return false;
        double t = q->fold && u < v ? -2. : 2.;
        double k = ((q->ax && x < 0) != (q->ay && y < 0)) ? -q->k : q->k;
        double aa = t * (x * m00 - y * m10), bb = t * (x * m01 - y * m11);
        double cc = k * (y * m00 + x * m10), dd = k * (y * m01 + x * m11);
        m00 = aa;
        m01 = bb;
        m10 = cc;
        m11 = dd;
        // The largest singular value of a real two by two matrix.
        double s = aa + dd, w = bb - cc, e = aa - dd, f = bb + cc;
        double norm = .5 * (sqrt(s * s + w * w) + sqrt(e * e + f * f));
        if (norm > 8) return false;
        // With |M| <= 8, |center| <= 4 and d <= 1/8 this allowance
        // covers the small rounding errors in both paths and bounds.
        err = factor * (2 * mag * err + d * d) + tol;
        d = norm * start + err + tol;
        if (d > .125 || !forward(q, &x, &y, a, b, r)) return false;
        if (d + fabs(x - x0) + fabs(y - y0) + tol < start) return true;
    }
    return false;
}

// One Newton step proposes a disk center closer to a fixed point.
// The solve is heuristic: it licenses no shortcut. The disk must
// include the actual starting state and pass the same rigorous return
// and intermediate guard tests as a disk centered on that state.
static bool centered_disk(const Quadratic *q, const Harmonics *h, double x, double y, double dx, double dy, double a,
                          double b, double r)
{
    double s = q->fold && fabs(x) < fabs(y) ? -2. : 2.;
    double k = ((q->ax && x < 0) != (q->ay && y < 0)) ? -q->k : q->k;
    double m = 1 - s * x, n = 1 - k * x, det = m * n + (s * y) * (k * y);
    if (!(fabs(det) > 0x1p-30)) return false;
    double u = x + (n * dx - s * y * dy) / det, v = y + (m * dy + k * y * dx) / det;
    double radius = sqrt((x - u) * (x - u) + (y - v) * (y - v)) + 0x1p-26;
    return radius < .004 && short_return(q, h, u, v, a, b, r, radius);
}

static bool second_disk(const Quadratic *q, const Harmonics *h, double x, double y, double dx, double dy, double a,
                        double b, double r)
{
    double u = x, v = y;
    if (!forward(q, &u, &v, a, b, r)) return false;
    double s1 = q->fold && fabs(x) < fabs(y) ? -2. : 2.;
    double s2 = q->fold && fabs(u) < fabs(v) ? -2. : 2.;
    double k1 = ((q->ax && x < 0) != (q->ay && y < 0)) ? -q->k : q->k;
    double k2 = ((q->ax && u < 0) != (q->ay && v < 0)) ? -q->k : q->k;
    double aa = 1 - s2 * (u * s1 * x - v * k1 * y), bb = s2 * (u * s1 * y + v * k1 * x);
    double cc = -k2 * (v * s1 * x + u * k1 * y), dd = 1 - k2 * (u * k1 * x - v * s1 * y);
    double det = aa * dd - bb * cc;
    if (!(fabs(det) > 0x1p-30)) return false;
    u = x + (dd * dx - bb * dy) / det;
    v = y + (aa * dy - cc * dx) / det;
    double radius = sqrt((x - u) * (x - u) + (y - v) * (y - v)) + 0x1p-26;
    return radius < .004 && short_return(q, h, u, v, a, b, r, radius);
}

// Some maps first apply a conditional replacement to one coordinate.
// If the replacement is a constant outside the continuation disk, the
// state can never change again after that predicate succeeds. The test
// itself may be a whole calculator subprogram. Evaluate it in batches
// of successive states, packing several paths together to keep lanes
// full even when only a few long-running paths remain.
typedef struct {
    int lane[FUNC_LANES], iteration[FUNC_LANES];
    double x[FUNC_LANES], y[FUNC_LANES];
    int end[FUNC_LANES];
} Events;

static inline void stop_event(const Quadratic *q, Registers *v, Events *e, int i)
{
    int j = e->lane[i];
    if (e->iteration[i] > e->end[j]) return;
    e->end[j] = e->iteration[i];
    e->x[j] = q->replace == q->x ? q->target : v[q->x].data.f[i];
    e->y[j] = q->replace == q->y ? q->target : v[q->y].data.f[i];
}

// Fold a turn into the distance to the nearest extremum. On [-pi/2,
// pi/2], the degree-six cosine has absolute error below .00092. At
// most two factors contribute. The .002 comparison margin also covers
// reduction roundoff for arguments up to 2^30 degrees. This filter
// changes no floating result: it only decides unambiguous comparisons.
#if defined(__aarch64__)
__attribute__((always_inline))
#endif
static inline Angles harmonic_vector(Angles t, double scale, double phase)
{
    t = t * scale + phase;
#if defined(__AVX2__)
    t -= _mm256_round_pd(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
    t -= vrndnq_f64(t);
#endif
    Angles x = (mask_sign(t, true) - .25) * 6.2831853071795864769;
    Angles s = x * x;
#if defined(__AVX2__)
    Angles c = 1. + s * (-.5 + s * (1. / 24. - s * (1. / 720.)));
    return _mm256_xor_pd(c, _mm256_and_pd(t, _mm256_set1_pd(-0.)));
#else
    Angles c = vfmsq_n_f64(vdupq_n_f64(1. / 24.), s, 1. / 720.);
    c = vfmaq_f64(vdupq_n_f64(-.5), s, c);
    c = vfmaq_f64(vdupq_n_f64(1.), s, c);
    uint64x2_t sign = vandq_u64(vreinterpretq_u64_f64(t), vdupq_n_u64(UINT64_C(1) << 63));
    return vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(c), sign));
#endif
}

static void harmonic_events(const Harmonics *h, const Quadratic *q, Registers *v, Events *e, int n)
{
    const double *u = v[h->y[0] ? q->y : q->x].data.f;
    const double *w = v[h->y[1] ? q->y : q->x].data.f;
    double a = h->scale[0] / 360., b = h->scale[1] / 360.;
    double s = h->cosine[0] ? .25 : 0, t = h->cosine[1] ? .25 : 0;
    for (int i = 0; i < n; i += ANGLES) {
        double gaps[ANGLES] = {0};
        if (n - i >= ANGLES) {
            Angles x, y;
            memcpy(&x, u + i, sizeof x);
            memcpy(&y, w + i, sizeof y);
            Angles value = harmonic_vector(x, a, s);
            if (h->count == 2) value *= harmonic_vector(y, b, t);
            Angles gap = h->below ? h->level - value : value - h->level;
#if defined(__AVX2__)
            if (!_mm256_movemask_pd(_mm256_cmp_pd(gap, _mm256_set1_pd(-.002), _CMP_GE_OQ))) continue;
#else
            if (vmaxvq_f64(gap) < -.002) continue;
#endif
            memcpy(gaps, &gap, sizeof gap);
        }
        for (int j = 0; j < ANGLES && i + j < n; ++j) {
            if (gaps[j] < -.002) continue;
            if (gaps[j] <= .002) {
                double z = trig_scalar(u[i + j] * h->scale[0], h->cosine[0]);
                if (h->count == 2) z *= trig_scalar(w[i + j] * h->scale[1], h->cosine[1]);
                if (z == h->level ? !h->inclusive : (z < h->level) != h->below) continue;
            }
            stop_event(q, v, e, i + j);
        }
    }
}

static bool test_events(const Loop *l, const Quadratic *q, Registers *bank, Registers *v, Events *e, int n,
                        const Harmonics *h)
{
    if (h) {
        harmonic_events(h, q, v, e, n);
        return true;
    }
    for (int j = 0; j < l->n; ++j)
        if (q->needs & (1u << j)) {
            const double *src = bank[l->arg[j].from].data.f;
            for (int i = 0; i < n; ++i) v[j].data.f[i] = src[e->lane[i]];
        }
    if (!run(l->body, q->prefix, v, n, NULL)) return false;
    const double *test = v[q->predicate].data.f;
    for (int i = 0; i < n; ++i)
        if (test[i]) stop_event(q, v, e, i);
    return true;
}

static bool guarded_orbits(const Loop *l, const Quadratic *q, Registers *bank, Registers *v, int count)
{
    const double *x0 = bank[l->arg[q->x].from].data.f, *y0 = bank[l->arg[q->y].from].data.f;
    double ca[FUNC_LANES], cb[FUNC_LANES];
    const double *a = bias_values(l, bank, q->a, ca, count), *b = bias_values(l, bank, q->b, cb, count);
    const double *r = bank[l->arg[q->r].from].data.f;
    const double *t = q->t >= 0 ? bank[l->arg[q->t].from].data.f : NULL;
    double *xd = bank[l->arg[q->x].to].data.f, *yd = bank[l->arg[q->y].to].data.f;
    double *td = t ? bank[l->arg[q->t].to].data.f : NULL;
    Harmonics h = {0};
    bool filtered = harmonics(l, q, &h) && fabs(q->k) <= 4;
    bool prove = l->predicate_only && filtered;
    // At active steps both coordinates are at most 4. A single
    // update including a constant bias then leaves both at most 64.
    for (int i = 0; filtered && i < count; ++i)
        if (fabs(x0[i]) > 64 || fabs(y0[i]) > 64 || r[i] > 16 || fabs(a[i]) > 8 || fabs(b[i]) > 8) filtered = false;
    Events e;
    // A short vector queue catches a harmonic stop before speculating
    // hundreds of further points. Keep full batches for the interpreter.
    int capacity = FUNC_LANES;
#if defined(__aarch64__)
    if (filtered) capacity = 32;
#endif
    int n = 0;
    for (int i = 0; i < count; ++i) {
        double x = x0[i], y = y0[i], sx = x, sy = y;
        int saved = 0;
        bool try_disk = false;
        e.end[i] = l->steps;
        if (l->predicate_only && x * x + y * y >= r[i]) {
            // Either result of the pending replacement is outside.
            e.end[i] = 0;
            e.x[i] = x;
            e.y[i] = y;
            continue;
        }
        for (int j = 0; j < l->steps;) {
            e.lane[n] = i;
            e.iteration[n] = j;
            v[q->x].data.f[n] = x;
            v[q->y].data.f[n] = y;
            if (++n == capacity) {
                if (!test_events(l, q, bank, v, &e, n, filtered ? &h : NULL)) return false;
                n = 0;
                if (e.end[i] < l->steps) break;
            }
            if (!forward(q, &x, &y, a[i], b[i], r[i])) {
                // A failed radial test stops the iteration too. The
                // preceding replacement still affects the final state.
                e.end[i] = j;
                e.x[i] = x;
                e.y[i] = y;
                break;
            }
            ++j;
            if (!memcmp(&x, &sx, sizeof x) && !memcmp(&y, &sy, sizeof y)) {
                // Every predicate in this exact cycle was enqueued.
                // Only its final phase remains to be reconstructed.
                if (l->predicate_only) break;
                int rest = (l->steps - j) % (j - saved);
                while (rest--) forward(q, &x, &y, a[i], b[i], r[i]);
                break;
            }
            if (try_disk) {
                double gap = fabs(x - sx) + fabs(y - sy);
                if (j == saved + 1 && gap < .004 && gap > 0x1p-26 &&
                    centered_disk(q, &h, sx, sy, x - sx, y - sy, a[i], b[i], r[i]))
                    break;
                if (j == saved + 2 && gap < .004 && gap > 0x1p-32 &&
                    second_disk(q, &h, sx, sy, x - sx, y - sy, a[i], b[i], r[i]))
                    break;
                if (gap < 0x1p-18) {
                    if (gap < 0x1p-20 && trapped(q, &h, sx, sy, a[i], b[i], r[i], gap, j - saved)) break;
                    double start = fmin(0x1p-16, fmax(0x1p-22, 32 * gap));
                    if (short_return(q, &h, sx, sy, a[i], b[i], r[i], start)) break;
                    try_disk = false;
                }
            }
            if (!(j & (j - 1))) {
                saved = j;
                sx = x;
                sy = y;
                try_disk = prove && j >= 8 && l->steps - j >= 16;
            }
        }
        if (e.end[i] == l->steps) {
            e.x[i] = x;
            e.y[i] = y;
        }
    }
    if (n && !test_events(l, q, bank, v, &e, n, filtered ? &h : NULL)) return false;
    for (int i = 0; i < count; ++i) {
        double z = t ? t[i] : 0;
        xd[i] = e.x[i];
        yd[i] = e.y[i];
        if (td) td[i] = e.end[i] ? z + e.end[i] * q->step : z;
    }
    return true;
}

// Check finite inputs, radius, isolated counter and one-way escape
// for every lane. Work in full vectors where possible. The scalar
// tail covers small batches as well as a non-multiple of ANGLES.
static bool __attribute__((noinline)) seed_orbits(Orbits *o, const double *x, const double *y, const double *a,
                                                  const double *b, const double *r, const double *t, double factor,
                                                  double duration, double outside, int count)
{
    typedef int64_t Test __attribute__((vector_size(sizeof(Angles))));
    int pos = 0;
    Test valid = (Test){0} - 1;
    for (; pos + ANGLES <= count; pos += ANGLES) {
        Angles xx, yy, aa, bb, rr, tt;
        memcpy(&xx, x + pos, sizeof xx);
        memcpy(&yy, y + pos, sizeof yy);
        memcpy(&aa, a + pos, sizeof aa);
        memcpy(&bb, b + pos, sizeof bb);
        memcpy(&rr, r + pos, sizeof rr);
        memcpy(&tt, t + pos, sizeof tt);
#if defined(__AVX2__)
        Angles root = _mm256_sqrt_pd(rr);
        Angles clock = _mm256_round_pd(tt, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
#else
        Angles root = vsqrtq_f64(rr);
        Angles clock = vrndq_f64(tt);
#endif
        Angles gap = (factor - 0x1p-38) * rr - root;
        valid &= (Test)(rr <= 16.);
        valid &= (Test)(gap > 0.);
        valid &= (Test)(aa * aa + bb * bb < gap * gap);
        valid &= (Test)(mask_sign(aa, true) <= 8.);
        valid &= (Test)(mask_sign(bb, true) <= 8.);
        valid &= (Test)(xx * xx + yy * yy < rr);
        valid &= (Test)(rr <= outside);
        valid &= (Test)(tt >= 0.);
        valid &= (Test)(tt + duration <= (double)INT32_MAX);
        valid &= (Test)(tt == clock);
        memcpy(o->x + pos, &xx, sizeof xx);
        memcpy(o->y + pos, &yy, sizeof yy);
        memcpy(o->a + pos, &aa, sizeof aa);
        memcpy(o->b + pos, &bb, sizeof bb);
    }
    for (int k = 0; k < ANGLES; ++k)
        if (!valid[k]) return false;
    for (int i = pos; i < count; ++i) {
        double gap = (factor - 0x1p-38) * r[i] - sqrt(r[i]);
        if (!(r[i] <= 16 && gap > 0 && a[i] * a[i] + b[i] * b[i] < gap * gap && fabs(a[i]) <= 8 && fabs(b[i]) <= 8 &&
              x[i] * x[i] + y[i] * y[i] < r[i] && outside >= r[i] && t[i] >= 0 && t[i] + duration <= INT32_MAX &&
              t[i] == trunc(t[i])))
            return false;
        o->x[i] = x[i];
        o->y[i] = y[i];
        o->a[i] = a[i];
        o->b[i] = b[i];
    }
    for (int i = 0; i < count; ++i) o->lane[i] = i;
    return true;
}

// A radial loop followed by the same map with an additional stopping
// condition can often be settled long before the handoff. This path
// requires a private handoff and a single observable final predicate
// beside the clock. On an invariant disk the second test is either
// always true or always false. In either case both counts are exact.
// Every unproved lane advances normally, including at the boundary.
static bool paired(const Instruction *op, int length, Registers *bank, Registers *scratch, int count, int *skip)
{
    const Loop *l = op->imm.loop, *last = l->next;
    Quadratic q, u;
    Harmonics h = {0};
    if (!l->feeds || length < 2 + last->suffix || op[1].op != REPEAT || op[1].imm.loop != last || !quadratic(l, &q) ||
        !quadratic(last, &u) || q.square || q.replace >= 0 || u.replace < 0 || q.t < 0 || u.t < 0 || q.k != u.k ||
        q.ax != u.ax || q.ay != u.ay || q.fold != u.fold || !same_bias(l, q.a, last, u.a) ||
        !same_bias(l, q.b, last, u.b) || l->arg[q.r].from != last->arg[u.r].from ||
        l->arg[q.x].to != last->arg[u.x].from || l->arg[q.y].to != last->arg[u.y].from ||
        l->arg[q.t].to != last->arg[u.t].from || !harmonics(last, &u, &h) || !(fabs(q.k) <= 4))
        return false;
    const double *x0 = bank[l->arg[q.x].from].data.f, *y0 = bank[l->arg[q.y].from].data.f;
    double ca[FUNC_LANES], cb[FUNC_LANES];
    const double *a = bias_values(l, bank, q.a, ca, count), *b = bias_values(l, bank, q.b, cb, count);
    const double *r = bank[l->arg[q.r].from].data.f, *t = bank[l->arg[q.t].from].data.f;
    double factor = fmin(1., fabs(q.k) * .5);
    double bound = fmax(1., fabs(q.k) * .5);
    double duration = l->steps * q.step, later = last->steps * u.step;
    Orbits o;
    if (!seed_orbits(&o, x0, y0, a, b, r, t, factor, duration, u.target * u.target, count)) return false;
    const double radius = 0x1p-12;
    double slope = .018 * (fabs(h.scale[0]) + fabs(h.scale[1]));
    int n = count;
    for (int j = 0; n && j < l->steps;) {
        int stride = j == 0 ? 16 : j < 80 ? 24 : 64;
        if (stride > l->steps - j) stride = l->steps - j;
        for (int i = n; i % WIDTH; ++i) o.x[i] = o.y[i] = o.a[i] = o.b[i] = 0;
        int live = 0;
        for (int pos = 0; pos < n; pos += WIDTH) {
            double xx[WIDTH], yy[WIDTH], norm[WIDTH], gap[WIDTH];
            advance(&q, &o, pos, stride, xx, yy, norm, true);
            for (int k = 0; k < WIDTH; k += ANGLES) {
                Angles x, y;
                memcpy(&x, xx + k, sizeof x);
                memcpy(&y, yy + k, sizeof y);
                Angles v = harmonic_vector(h.y[0] ? y : x, h.scale[0] / 360., h.cosine[0] ? .25 : 0);
                if (h.count == 2) v *= harmonic_vector(h.y[1] ? y : x, h.scale[1] / 360., h.cosine[1] ? .25 : 0);
                Angles d = h.below ? h.level - v : v - h.level;
#if defined(__aarch64__)
                // seed_orbits proves r > 1 and paired excludes square
                // guards. Below .25 the next radial step is unconditional.
                // Use zero for a gap that fails either disk inequality.
                Angles size = vld1q_f64(norm + k);
                Angles nx = vld1q_f64(o.a + pos + k) + mask_sign(x * x - y * y, q.fold);
                Angles ny = vld1q_f64(o.b + pos + k) + (mask_sign(x, q.ax) * mask_sign(y, q.ay)) * q.k;
                Angles delta = vabsq_f64(x - nx) + vabsq_f64(y - ny) + 0x1p-38;
                Angles room = 1. - bound * (2 * vsqrtq_f64(size) + radius);
                uint64x2_t ok = (uint64x2_t)(size < .25) & (uint64x2_t)(vabsq_f64(d) > .00201);
                ok &= (uint64x2_t)(delta < radius * room);
                ok &= (uint64x2_t)(delta * slope < (vabsq_f64(d) - .00201) * room);
                d = vbslq_f64(ok, d, vdupq_n_f64(0));
#endif
                memcpy(gap + k, &d, sizeof d);
            }
            for (int k = 0; k < WIDTH && pos + k < n; ++k) {
                int i = pos + k, lane = o.lane[i];
                double x = xx[k], y = yy[k], aa = o.a[i], bb = o.b[i];
                if (!(norm[k] < r[lane])) {
                    x = o.x[i];
                    y = o.y[i];
                    int it = j;
                    while (it < j + stride && forward(&q, &x, &y, aa, bb, r[lane])) ++it;
                    o.sx[lane] = t[lane] + it * q.step;
                    o.sy[lane] = 0;
                    continue;
                }
                // Outside the escape disk the map cannot return. Its
                // radius is also strictly greater than 1. Inside the
                // small disk, test displacement + Lipschitz bound.
#if defined(__aarch64__)
                bool solved = gap[k] != 0;
#else
                bool solved = false;
                if (norm[k] < .25 && fabs(gap[k]) > .00201) {
                    double v = x, w = y;
                    forward(&q, &v, &w, aa, bb, r[lane]);
                    double delta = fabs(x - v) + fabs(y - w) + 0x1p-38;
                    // Some d below radius must contain the displaced
                    // image while preserving the gate. Eliminate d
                    // from both inequalities to avoid dividing by
                    // the slack or by a possibly zero frequency.
                    double room = 1. - bound * (2 * sqrt(norm[k]) + radius);
                    solved = delta < radius * room && delta * slope < (fabs(gap[k]) - .00201) * room;
                }
#endif
                if (solved) {
                    bool pass = gap[k] < 0;
                    o.sx[lane] = t[lane] + duration + (pass ? later : 0);
                    o.sy[lane] = pass;
                    continue;
                }
                o.x[live] = x;
                o.y[live] = y;
                o.a[live] = aa;
                o.b[live] = bb;
                o.lane[live++] = lane;
            }
        }
        j += stride;
        n = live;
    }
    if (n) {
        // Only the two coordinate vectors are needed as scratch by
        // the verified harmonic predicate. Pack the surviving lanes
        // above those vectors in the existing loop workspace.
        Loop rem = *last;
        Registers *dense = scratch + PARAMS;
        for (int j = 0; j < rem.n; ++j) rem.arg[j].from = rem.arg[j].to = j;
        for (int i = 0; i < n; ++i) {
            int lane = o.lane[i];
            dense[u.x].data.f[i] = o.x[i];
            dense[u.y].data.f[i] = o.y[i];
            if (u.a.parameter >= 0) dense[u.a.parameter].data.f[i] = a[lane];
            if (u.b.parameter >= 0) dense[u.b.parameter].data.f[i] = b[lane];
            dense[u.r].data.f[i] = r[lane];
            dense[u.t].data.f[i] = t[lane] + duration;
        }
        if (!guarded_orbits(&rem, &u, dense, scratch, n)) return false;
        for (int i = 0; i < n; ++i) {
            int lane = o.lane[i];
            double x = dense[u.x].data.f[i], y = dense[u.y].data.f[i];
            bool pass = x * x + y * y < r[lane];
            if (pass) {
                double value = 1;
                for (int k = 0; k < h.count; ++k) value *= trig_scalar((h.y[k] ? y : x) * h.scale[k], h.cosine[k]);
                pass = value == h.level ? !h.inclusive : (value < h.level) != h.below;
            }
            o.sx[lane] = dense[u.t].data.f[i];
            o.sy[lane] = pass;
        }
    }
    *skip = 1 + last->suffix;
    memcpy(bank[last->arg[u.t].to].data.f, o.sx, (size_t)count * sizeof(double));
    memcpy(bank[op[*skip].d].data.f, o.sy, (size_t)count * sizeof(double));
    return true;
}

// For a folded second input, the vertical displacement has fixed
// sign throughout x <= 0. Certify the forward-invariant set
//   -M <= x <= 0, |y| <= B, a + (x*x - y*y) <= 0
// with B = |b| and M = -(a - B*B). The first two bounds are direct.
// To preserve the third, subdivide |x|. In each strip the smallest
// |y'| occurs no earlier than cancellation of b, and |x'| is at most
// the magnitude of the lower horizontal endpoint. Use the same ordered
// operations as the map: IEEE rounding is monotone on these intervals.
static inline double vertical(const Quadratic *q, double x, double y, double b)
{
    if (q->ax) x = fabs(x);
    double p = (x * y) * q->k;
    return b + p;
}

static bool enclosed(const Quadratic *q, double a, double b, double r, double x, double y)
{
    if (!(a < 0 && a >= -1 && x <= 0 && fabs(b) <= 1)) return false;
    double h = fabs(b), m = -(a - h * h);
    if (m * m + h * h >= r || x < -m || fabs(y) > h || a + (x * x - y * y) > 0) return false;
    if (fabs(vertical(q, -m, h, b)) > h) return false;
    double lo = 0;
    for (int i = 1; i <= 32; ++i) {
        double hi = m * (i / 32.);
        double u = a + (lo * lo - h * h);
        if (a + u * u <= 0) return true;
        double v = vertical(q, -hi, h, b);
        if (signbit(v) != signbit(b)) v = 0;
        if (a + (u * u - v * v) > 0) return false;
        lo = hi;
    }
    return true;
}

// For x' = a + |x*x-y*y| and y' = b + k*x*y, reflect y
// if necessary so b >= 0. In [a,0] x [0,b] the only possible
// exit is through y' < 0 when c*c <= -a, c = max(-a,b).
// Prove that three consecutive points in the box imply a fourth.
// Only a predicate and counter are observable at the end.
static bool folded_box(double a, double b, double k, double r, double x, double y)
{
    if (b < 0) {
        b = -b;
        y = -y;
    }
    if (!(a < 0 && a >= -1 && b <= 1 && x >= a && x <= 0 && y >= 0 && y <= b)) return false;
    double c = fmax(-a, b);
    if (a + c * c > 0 || a * a + b * b >= r) return false;
    if (b + (a * b) * k >= 0) return true;
    double next = b + (x * y) * k;
    if (next < 0 || b + ((a + fabs(x * x - y * y)) * next) * k < 0) return false;

    // Bound the middle point for each y strip [lo,hi]. A predecessor
    // producing y <= hi must have both magnitudes >= d whenever
    // b - (c*d)*k > hi. Check the rounded inequality directly. The
    // difference of the predecessor's squares then bounds x above.
    double lo = 0;
    for (int i = 1; i <= 16; ++i) {
        double hi = b * (i / 16.);
        double d = (b - hi) / (k * c) * (1. - 0x1p-40);
        if (!(d <= c && b + (-c * d) * k > hi)) d = 0;
        double u = a + (c * c - d * d);
        // Its successor has y <= top and x >= left. Test the
        // successor's vertical step using ordered interval endpoints.
        double top = b + (u * lo) * k;
        double left = hi < -u ? a + (u * u - hi * hi) : a;
        if (top > 0 && b + (left * top) * k < 0) return false;
        lo = hi;
    }
    return true;
}

static bool orbits(const Loop *l, const Quadratic *q, Registers *bank, Registers *scratch, int count)
{
    Orbits o;
    const double *x0 = bank[l->arg[q->x].from].data.f, *y0 = bank[l->arg[q->y].from].data.f;
    double ca[FUNC_LANES], cb[FUNC_LANES];
    const double *a = bias_values(l, bank, q->a, ca, count), *b = bias_values(l, bank, q->b, cb, count);
    const double *r = bank[l->arg[q->r].from].data.f;
    const double *t = q->t >= 0 ? bank[l->arg[q->t].from].data.f : NULL;
    double *xd = bank[l->arg[q->x].to].data.f, *yd = bank[l->arg[q->y].to].data.f;
    double *td = t ? bank[l->arg[q->t].to].data.f : NULL;
    bool outward = true;
    double factor = fmin(1., fabs(q->k) * 0.5);
    for (int i = 0; i < count; ++i) {
        if (!isfinite(x0[i]) || !isfinite(y0[i]) || !isfinite(a[i]) || !isfinite(b[i]) ||
            !(r[i] > 0 && r[i] <= 0x1p64) || (q->replace >= 0 && q->target * q->target < r[i]) ||
            (t && !(t[i] >= 0 && t[i] <= INT32_MAX && t[i] == trunc(t[i]))))
            return false;
        // Outside a disk of squared radius R, the quadratic term has
        // norm at least min(1, |k|/2)*R. By the reverse triangle
        // inequality, if subtracting the bias still leaves more than
        // sqrt(R), no later step can reenter. Reserve over a thousand
        // ulps of R for the rounded products, norm and additions.
        if (outward && q->replace < 0) {
            // The square contains a disk of radius r and lies
            // inside a disk of radius sqrt(2)*r.
            double lower = q->square ? r[i] * r[i] : r[i];
            double gap = (factor - 0x1p-38) * lower - sqrt(q->square ? 2 * lower : lower);
            if (!(gap > 0 && a[i] * a[i] + b[i] * b[i] < gap * gap)) outward = false;
        }
    }
    if (q->replace >= 0) return guarded_orbits(l, q, bank, scratch, count);
    for (int i = 0; i < count; ++i) {
        o.x[i] = x0[i];
        o.y[i] = y0[i];
        o.a[i] = a[i];
        o.b[i] = b[i];
        o.limit[i] = r[i];
        o.lane[i] = i;
        o.end[i] = l->steps;
    }
    int saved = 0, stop = l->steps;
    for (int j = 0, block = 0; count; ++block) {
        // Align full blocks to the final iteration. A bitwise return
        // after a single block then finishes all remaining periods
        // immediately, even when the program length is odd.
        int span = block == 0 ? 4 : block == 1 ? 8 : block < 16 ? 2 * STRIDE : 6 * STRIDE;
        if ((block == 2 || block == 16) && (l->steps - j) % span) span = (l->steps - j) % span;
        int stride = stop - j < span ? stop - j : span;
        stop = l->steps;
        int live = 0;
        bool certify = l->predicate_only &&
                       ((block == 2 && q->ay && !q->fold) || (block == 16 && l->steps - j >= 512 && q->fold && !q->ax &&
                                                              !q->ay && q->k > 0 && isfinite(q->k)));
        bool save = block < 4 || !(block & (block - 1));
        bool test_disk = save && block >= 4 && l->predicate_only && !q->square && l->steps - j >= 512;
        if (save) {
            saved = j;
            memcpy(o.sx, o.x, (size_t)count * sizeof(double));
            memcpy(o.sy, o.y, (size_t)count * sizeof(double));
        }
        for (int i = count; i % WIDTH; ++i) { o.x[i] = o.y[i] = o.a[i] = o.b[i] = 0; }
        for (int pos = 0; pos < count; pos += WIDTH) {
            double next_x[WIDTH], next_y[WIDTH], peak[WIDTH];
            advance(q, &o, pos, stride, next_x, next_y, peak, outward);
            for (int k = 0; k < WIDTH && pos + k < count; ++k) {
                int i = pos + k, end = o.end[i], it = l->steps;
                double x = next_x[k], y = next_y[k];
                if (!(peak[k] < o.limit[i])) {
                    x = o.x[i];
                    y = o.y[i];
                    it = j;
                    while (it < j + stride && forward(q, &x, &y, o.a[i], o.b[i], o.limit[i])) ++it;
                    end = j + stride;
                } else if (certify && (q->fold ? folded_box(o.a[i], o.b[i], q->k,
                                                            q->square ? o.limit[i] * o.limit[i] : o.limit[i], x, y)
                                               : enclosed(q, o.a[i], o.b[i],
                                                          q->square ? o.limit[i] * o.limit[i] : o.limit[i], x, y))) {
                    // The counter advances on every remaining step. The
                    // current point witnesses the terminal predicate.
                    end = j + stride;
                } else if (!memcmp(o.x + i, &x, sizeof x) && !memcmp(o.y + i, &y, sizeof y)) {
                    end = j + stride + (end - j - stride) % stride;
                } else if (end == l->steps && !memcmp(o.sx + i, &x, sizeof x) && !memcmp(o.sy + i, &y, sizeof y)) {
                    int period = j + stride - saved;
                    end = j + stride + (end - j - stride) % period;
                }
                // At exponentially spaced checkpoints a nearby return
                // suggests a radius. Only the composition bound, including
                // every intermediate radial test, can retire this lane.
                if (test_disk && end != j + stride) {
                    double gap = fabs(x - o.x[i]) + fabs(y - o.y[i]);
                    if (gap < 0x1p-10) {
                        double radius = fmin(0x1p-8, fmax(0x1p-24, 16 * gap));
                        if (short_return(q, NULL, x, y, o.a[i], o.b[i], o.limit[i], radius)) end = j + stride;
                    }
                }
                if (end == j + stride) {
                    int lane = o.lane[i];
                    double z = t ? t[lane] : 0;
                    xd[lane] = x;
                    yd[lane] = y;
                    if (td) td[lane] = it ? z + it * q->step : z;
                } else {
                    if (i != live) {
                        o.lane[live] = o.lane[i];
                        o.a[live] = o.a[i];
                        o.b[live] = o.b[i];
                        o.limit[live] = o.limit[i];
                        o.sx[live] = o.sx[i];
                        o.sy[live] = o.sy[i];
                    }
                    if (end < stop) stop = end;
                    o.x[live] = x;
                    o.y[live] = y;
                    o.end[live] = end;
                    ++live;
                }
            }
        }
        count = live;
        j += stride;
    }
    return true;
}
#endif

static bool unchanged(const Loop *l, Registers *v, const Registers *prev, int lane)
{
    for (int j = 0; j < l->n; ++j) {
        const Parameter *a = l->arg + j;
        if (a->result < 0) continue;
        double x = prev[j].data.f[lane], y = v[j].data.f[lane];
        if (!memcmp(&x, &y, sizeof x)) continue;
        // The step bound in counter() keeps this integral sequence
        // below 2^53 for every possible remaining iteration.
        if (!a->counter || !(x >= 0 && x <= INT32_MAX && x == trunc(x))) return false;
    }
    return true;
}

static bool repeat(const Loop *l, Registers *bank, Registers *v, int count)
{
#ifdef ANGLES
    Quadratic q;
    if (quadratic(l, &q) && orbits(l, &q, bank, v, count)) return true;
#endif
    int lane[FUNC_LANES], finish[FUNC_LANES];
    Registers *prev = v + PARAMS + l->width;
    int total = l->steps;
    for (int i = 0; i < count; ++i) {
        lane[i] = i;
        finish[i] = total;
    }
    for (int j = 0; j < l->n; ++j) memcpy(v[j].data.f, bank[l->arg[j].from].data.f, (size_t)count * sizeof(double));

    // Brent cycle detection on the live state, with a few extra early
    // checkpoints for lanes reaching fixed points quickly. After a match
    // only whole periods can be skipped. Run the remainder in the usual
    // vector batches, compacting as individual lanes finish.
    // Check immediately for fixed points and short periods, then
    // amortize the comparison. A residual cycle tail may shorten a
    // block for everyone, never advancing past a lane's final state.
    int saved = 0, done = 0, stop = total;
    for (int block = 1; count; ++block) {
        int span = block == 1 ? 1 : block == 2 ? 2 : block == 3 ? 3 : block < 12 ? STRIDE : 6 * STRIDE;
        if (span > stop - done) span = stop - done;
        stop = total;
        if (block <= 6 || !(block & (block - 1))) {
            saved = done;
            for (int j = 0; j < l->n; ++j)
                if (l->arg[j].result >= 0) memcpy(prev[j].data.f, v[j].data.f, (size_t)count * sizeof(double));
        }
        int width = count;
#ifdef ANGLES
        // Duplicate a valid lane for any SIMD padding, including its
        // guard values, so it cannot cause a spurious arithmetic error.
        width = (count + ANGLES - 1) & -ANGLES;
        for (int i = count; i < width; ++i)
            for (int j = 0; j < l->n; ++j) v[j].data.f[i] = v[j].data.f[0];
#endif
        for (int i = 0; i + 1 < span; i += 2)
            if (!run(l->passes, 2 * l->width, v, width, NULL)) return false;
        if (span & 1) {
            if (!run(l->passes, l->width, v, width, NULL)) return false;
            for (int j = 0; j < l->n; ++j)
                if (l->arg[j].result >= 0)
                    memcpy(v[j].data.f, v[PARAMS + l->arg[j].result].data.f, (size_t)count * sizeof(double));
        }
        done += span;
        int n = 0;
        int period = done - saved;
        int cycles = (total - done) / period;
        for (int i = 0; i < count; ++i) {
            if (cycles && finish[i] == total && unchanged(l, v, prev, i)) {
                finish[i] -= cycles * period;
                for (int j = 0; j < l->n; ++j)
                    if (l->arg[j].counter) {
                        double y = v[j].data.f[i], x = prev[j].data.f[i];
                        if (y != x) v[j].data.f[i] = y + cycles * (y - x);
                    }
            }
            if (finish[i] == done) {
                for (int j = 0; j < l->n; ++j) {
                    const Parameter *a = l->arg + j;
                    if (a->result >= 0) bank[a->to].data.f[lane[i]] = v[j].data.f[i];
                }
            } else {
                if (finish[i] < stop) stop = finish[i];
                if (n != i) {
                    lane[n] = lane[i];
                    finish[n] = finish[i];
                    for (int j = 0; j < l->n; ++j) {
                        v[j].data.f[n] = v[j].data.f[i];
                        if (l->arg[j].result >= 0) prev[j].data.f[n] = prev[j].data.f[i];
                    }
                }
                ++n;
            }
        }
        count = n;
    }
    return true;
}

// Masked increments keep their old bit pattern for an inactive lane.
// In particular an inactive -0 must not turn into +0 by adding zero.
static inline void increment(const Instruction *op, double *d, const double *x, const double *y, const double *z,
                             int count)
{
    bool absolute = op->consumed == 4, fixed = op->consumed >= 3;
    double k = op->imm.num, threshold = fixed ? op[1].imm.num : 0;
    int i = 0;
#ifdef ANGLES
    for (; i + ANGLES <= count; i += ANGLES) {
        Angles a, b = {0}, c;
        memcpy(&a, x + i, sizeof a);
        memcpy(&c, z + i, sizeof c);
        if (absolute) a = mask_sign(a, true);
        if (fixed) b += threshold;
        else memcpy(&b, y + i, sizeof b);
        if (op->shift) {
            Angles t = a;
            a = b;
            b = t;
        }
#if defined(__AVX2__)
        Angles selected = _mm256_blendv_pd(c, c + k, _mm256_cmp_pd(a, b, _CMP_LT_OQ));
#else
        Angles selected = vbslq_f64(vcltq_f64(a, b), c + k, c);
#endif
        memcpy(d + i, &selected, sizeof selected);
    }
#endif
    for (; i < count; ++i) {
        double a = absolute ? fabs(x[i]) : x[i], b = fixed ? threshold : y[i];
        d[i] = (op->shift ? a > b : a < b) ? z[i] + k : z[i];
    }
}

// A merged destination can alias a source. Read both operands of
// the current lane before writing, with all shifts already in [0,31].
static void bit_pass(const Instruction *op, Registers *bank, int count)
{
    const Instruction *q = op + 1;
    const uint32_t *x = bank[op->a].data.u, *y = bank[op->b].data.u;
    uint32_t *d = bank[op->d].data.u;
    unsigned a = op->shift, b = q->shift;
    uint32_t m = op->imm.u.value, n = q->imm.u.value, offset = 0, mask = UINT32_MAX;
    if (op->consumed == 2) {
        const Instruction *post = q + 1;
        if (post->op == UADDC) offset = post->imm.u.value;
        else {
            mask = post->imm.u.value;
            if (post->op == UADD_CONST_MASK) offset = post->imm.u.reciprocal;
        }
    }
#define PAIR(L, OP, R)                                                                           \
    do {                                                                                         \
        for (int i = 0; i < count; ++i) d[i] = (((x[i] L a)OP((y[i] R b) & n)) + offset) & mask; \
    } while (0)
#define CASCADE(L, R)                                     \
    do {                                                  \
        for (int i = 0; i < count; ++i) {                 \
            uint32_t t = x[i] ^ ((x[i] L a) & m);         \
            d[i] = ((t ^ ((t R b) & n)) + offset) & mask; \
        }                                                 \
    } while (0)
    if (op->op == FUNNEL) {
        switch ((Code)q->op) {
        case UOR_LSL: PAIR(>>, |, <<); break;
        case UOR_LSR: PAIR(<<, |, >>); break;
        case UXOR_LSL: PAIR(>>, ^, <<); break;
        case UXOR_LSR: PAIR(<<, ^, >>); break;
        case UAND_LSL: PAIR(>>, &, <<); break;
        case UAND_LSR: PAIR(<<, &, >>); break;
        case UADD_LSL: PAIR(>>, +, <<); break;
        case UADD_LSR: PAIR(<<, +, >>); break;
        default: break;
        }
    } else if (op->op == XOR_LEFT) {
        if (q->op == UXOR_LSL) CASCADE(<<, <<);
        else CASCADE(<<, >>);
    } else {
        if (q->op == UXOR_LSL) CASCADE(>>, <<);
        else CASCADE(>>, >>);
    }
#undef CASCADE
#undef PAIR
}

static void residue_pass(const Instruction *op, Registers *bank, int count)
{
    const Instruction *r = op + 1;
    const uint32_t *x = bank[op->a].data.u, *y = bank[op->b].data.u;
    uint32_t *out = bank[op->d].data.u;
    uint32_t k = r->imm.u.value, inv = r->imm.u.reciprocal;
    bool single = op->op == BIASED_RESIDUE;
    bool full = r->op == UREM32 || r->op == UADD_REM32;
    uint32_t scale = single ? op->imm.u.reciprocal : op->imm.u.value;
    uint32_t bias = single ? op->imm.u.value : op->imm.u.reciprocal;
    int i = 0;
#ifdef SHORT_CHAINS
    Words m = (Words){0} + k, reciprocal = (Words){0} + inv;
    for (; i + WORD_LANES <= count; i += WORD_LANES) {
        Words u, v = {0};
        memcpy(&u, x + i, sizeof u);
        if (!single) memcpy(&v, y + i, sizeof v);
        Words z = u * scale + v + bias;
        Words q = high_word(z, reciprocal);
        if (!full) q >>= r->shift;
        Words value = z - q * m;
        if (full) value -= (Words)(value >= m) & m;
        memcpy(out + i, &value, sizeof value);
    }
#endif
    for (; i < count; ++i) {
        uint32_t z = x[i] * scale + (single ? 0 : y[i]) + bias;
        out[i] = full ? residue32(z, k, inv) : residue(z, k, inv, r->shift);
    }
}

// A destination may reuse one of the source registers after merging.
// Read all operands for this lane before writing. No contraction.
static void real_pass(const Instruction *op, Registers *bank, int count)
{
    double *d = bank[op->d].data.f;
    const double *x = bank[op->a].data.f, *y = bank[op->b].data.f, *z = bank[op->c].data.f;
    double k = op->imm.num;
    int order = op->shift & 3;
#define EACH(expr)                                     \
    do {                                               \
        for (int i = 0; i < count; ++i) d[i] = (expr); \
    } while (0)
#define COMBINE(u, v, s)                          \
    do {                                          \
        if (order == 1) EACH(((u) - (v)) s);      \
        else if (order == 2) EACH(((v) - (u)) s); \
        else EACH(((u) + (v)) s);                 \
    } while (0)
    if (op->op == LINEAR) {
        double g = op[1].imm.num;
        if (op->consumed == 3) {
            double b = op[3].imm.num;
            COMBINE(x[i] * k, y[i] * g, +b);
        } else COMBINE(x[i] * k, y[i] * g, );
    } else if (op->op == SCALE_SUM) {
        COMBINE(x[i] * k, y[i], );
    } else if (op->op == PRODUCT_SUM) {
        COMBINE(x[i] * z[i], y[i], );
    } else if (op->op == DOUBLE_SCALE) {
        double g = op[2].imm.num;
        if (op->shift / 4 == 1) COMBINE((x[i] * k - y[i]) * g, z[i], );
        else if (op->shift / 4 == 2) COMBINE((y[i] - x[i] * k) * g, z[i], );
        else COMBINE((x[i] * k + y[i]) * g, z[i], );
    } else if (op->op == PRODUCT4) {
        const double *w = bank[op->imm.u.value].data.f;
        switch (op->shift) {
        case SUM_FIRST: EACH((x[i] + y[i]) * z[i] * w[i]); break;
        case DIFFERENCE_FIRST: EACH((x[i] - y[i]) * z[i] * w[i]); break;
        case FOUR_FACTORS: EACH(x[i] * y[i] * z[i] * w[i]); break;
        case SUM_LAST: EACH(x[i] * y[i] * z[i] + w[i]); break;
        case DIFFERENCE_LAST: EACH(x[i] * y[i] * z[i] - w[i]); break;
        case SUBTRACT_PRODUCT: EACH(w[i] - x[i] * y[i] * z[i]); break;
        }
    } else if (op->op == ABS_PRODUCT) EACH(fabs(x[i] * y[i]) + k);
    else increment(op, d, x, y, z, count);
#undef COMBINE
#undef EACH
}

static bool run(const Instruction *code, int length, Registers *bank, int count, Registers *scratch)
{
    for (int pc = 0; pc < length; ++pc) {
        const Instruction *op = code + pc;
        if (op->op >= FUNNEL && op->op <= XOR_RIGHT) {
            bit_pass(op, bank, count);
            pc += op->consumed;
            continue;
        }
        if (op->op == SCALED_RESIDUE || op->op == BIASED_RESIDUE) {
            residue_pass(op, bank, count);
            ++pc;
            continue;
        }
        if (op->op >= LINEAR && op->op <= MASK_SUM) {
            real_pass(op, bank, count);
            pc += op->consumed;
            continue;
        }
        if (op->op == REPEAT) {
            const Loop *l = op->imm.loop;
#ifdef ANGLES
            int skip;
            if (scratch && l->feeds && paired(op, length - pc, bank, scratch, count, &skip)) {
                pc += skip;
                continue;
            }
#endif
            if (!scratch || !repeat(l, bank, scratch, count)) return false;
            continue;
        }
        Vector *restrict d = &bank[op->d].data;
        const Vector *a = &bank[op->a].data, *b = &bank[op->b].data, *c = &bank[op->c].data;
        double scalar_value = op->imm.num;
        uint32_t k = op->imm.u.value;
        switch ((Code)op->op) {
#ifdef SHORT_CHAINS
        case CHAIN: chain_run(op, bank, count, 0); break;
#endif
        case NUM: FLOAT_LOOP(scalar_value); break;
        case ADD: FLOAT_LOOP(A + B); break;
        case SUB: FLOAT_LOOP(A - B); break;
        case MUL: FLOAT_LOOP(A * B); break;
        case DIV: FLOAT_LOOP(A / B); break;
        case ADDC: FLOAT_LOOP(A + scalar_value); break;
        case SUBC: FLOAT_LOOP(A - scalar_value); break;
        case MULC: FLOAT_LOOP(A * scalar_value); break;
        case SCALED_MUL: FLOAT_LOOP((A * B) * scalar_value); break;
        case DIVC: FLOAT_LOOP(A / scalar_value); break;
        case NEG: FLOAT_LOOP(-A); break;
        case ABS: FLOAT_LOOP(fabs(A)); break;
        case SQRT: FLOAT_LOOP(sqrt(A)); break;
        case POWER: FLOAT_LOOP(pow(A, B)); break;
        case ATAN: FLOAT_LOOP(ps_atan(A, B)); break;
        case BAND: FLOAT_LOOP(A != 0 && B != 0); break;
        case BOR: FLOAT_LOOP(A != 0 || B != 0); break;
        case BXOR: FLOAT_LOOP(A != B); break;
        case IDIV:
        case REM:
        case IAND:
        case IOR:
        case IXOR:
        case INOT:
        case SHIFT:
            for (int i = 0; i < count; ++i) {
                if (op->guarded && !c->f[i]) {
                    d->f[i] = 0;
                    continue;
                }
                if (!int_result((Code)op->op, A, op->op == INOT ? 0 : B, d->f + i)) return false;
            }
            break;
        case LN: logarithms(d->f, a->f, count); break;
        case LOG10: FLOAT_LOOP(log10(A)); break;
        case SIN: trig(d->f, a->f, count, false); break;
        case COS: trig(d->f, a->f, count, true); break;
        case FLOOR: FLOAT_LOOP(floor(A)); break;
        case CEIL: FLOAT_LOOP(ceil(A)); break;
        case TRUNC: FLOAT_LOOP(trunc(A)); break;
        case CVI:
            for (int i = 0; i < count; ++i) {
                double val = trunc(A);
                if (!(val >= INT32_MIN && val <= INT32_MAX)) {
                    if (!op->guarded || c->f[i]) return false;
                    val = 0;
                }
                d->f[i] = (int32_t)val;
            }
            break;
        case ROUND: FLOAT_LOOP(ps_round(A)); break;
        case EQ: FLOAT_LOOP(A == B); break;
        case NE: FLOAT_LOOP(A != B); break;
        case LT: FLOAT_LOOP(A < B); break;
        case LE: FLOAT_LOOP(A <= B); break;
        case GT: FLOAT_LOOP(A > B); break;
        case GE: FLOAT_LOOP(A >= B); break;
        case NOT: FLOAT_LOOP(A == 0); break;
        case CHOOSE: FLOAT_LOOP(c->f[i] != 0 ? A : B); break;
        case TO_UINT: UINT_LOOP((uint32_t)(int32_t)A); break;
        case TO_REAL: FLOAT_LOOP((double)U); break;
        case UCHOOSE: UINT_LOOP(c->f[i] != 0 ? U : V); break;
        case UDIV: UINT_LOOP(quotient(U, op->imm.u.reciprocal, op->shift)); break;
        case UADD: UINT_LOOP(U + V); break;
        case UMUL: UINT_LOOP(U * V); break;
        case UAND: UINT_LOOP(U & V); break;
        case UOR: UINT_LOOP(U | V); break;
        case UXOR: UINT_LOOP(U ^ V); break;
        case UADDC: UINT_LOOP(U + k); break;
        case UMULC: UINT_LOOP(U * k); break;
        case UANDC: UINT_LOOP(U & k); break;
        case UORC: UINT_LOOP(U | k); break;
        case USHL: UINT_LOOP(U << k); break;
        case USHR: UINT_LOOP(U >> k); break;
        case UXORC: UINT_LOOP(U ^ k); break;
        case UMUL_ADD: UINT_LOOP(U * V + k); break;
        case UMULC_ADD: UINT_LOOP(U * op->imm.u.reciprocal + k); break;
        case UADD_MASK: UINT_LOOP((U + V) & k); break;
        case UADD_CONST_MASK: UINT_LOOP((U + op->imm.u.reciprocal) & k); break;
        case UOR_LSL: UINT_LOOP(U | ((V << op->shift) & k)); break;
        case UOR_LSR: UINT_LOOP(U | ((V >> op->shift) & k)); break;
        case UXOR_LSL: UINT_LOOP(U ^ ((V << op->shift) & k)); break;
        case UXOR_LSR: UINT_LOOP(U ^ ((V >> op->shift) & k)); break;
        case UAND_LSL: UINT_LOOP(U & ((V << op->shift) & k)); break;
        case UAND_LSR: UINT_LOOP(U & ((V >> op->shift) & k)); break;
        case UADD_LSL: UINT_LOOP(U + ((V << op->shift) & k)); break;
        case UADD_LSR: UINT_LOOP(U + ((V >> op->shift) & k)); break;
        case UXOR_MASK: UINT_LOOP((U ^ V) & k); break;
        case UREDUCE: UINT_LOOP(U >= k ? U - k : U); break;
        case UADD_REDUCE: UINT_LOOP(U + V >= k ? U + V - k : U + V); break;
        case UREM32: UINT_LOOP(residue32(U, k, op->imm.u.reciprocal)); break;
        case UADD_REM32: UINT_LOOP(residue32(U + V, k, op->imm.u.reciprocal)); break;
        case UREM: UINT_LOOP(residue(U, k, op->imm.u.reciprocal, op->shift)); break;
        case UADD_REM: UINT_LOOP(residue(U + V, k, op->imm.u.reciprocal, op->shift)); break;
        case UXOR_REM: UINT_LOOP(residue(U ^ V, k, op->imm.u.reciprocal, op->shift)); break;
        default: return false;
        }
    }
    return true;
}

static double lerp(const double *v, double t)
{
    if (t <= 0) return v[0];
    if (t >= 1) return v[1];
    if (signbit(v[0]) != signbit(v[1])) return v[0] * (1 - t) + v[1] * t;
    return v[0] + (v[1] - v[0]) * t;
}

static double fraction(const double *v, double x)
{
    double span = v[1] - v[0];
    if (!isfinite(span)) return (x * .5 - v[0] * .5) / (v[1] * .5 - v[0] * .5);
    return (x - v[0]) / span;
}

// Samples are packed MSB first, with no row padding. The size product
// and the full bit extent have been checked before evaluation.
static uint32_t sample(const Function *f, size_t index)
{
    const Byte *p = f->samples.data;
    unsigned bits = (unsigned)f->bits;
    if (bits == 8) return p[index];
    size_t bit = index * bits;
    p += bit / 8;
    if (bits < 8) return (*p >> (8 - bits - (bit & 7))) & ((1u << bits) - 1);
    uint32_t v = (uint32_t)p[0] * 256 + p[1];
    if (bits == 12) return bit & 4 ? v & 4095 : v >> 4;
    if (bits >= 24) v = (v << 8) + p[2];
    if (bits == 32) v = (v << 8) + p[3];
    return v;
}

typedef struct {
    int width;
    size_t offset[4];
    double weight[4];
} Axis;

static void interpolate(const Function *f, const Axis *a, int d, size_t pos, double w, double *out)
{
    if (!d) {
        for (int j = 0; j < f->outputs; ++j) out[j] += w * sample(f, pos + j);
        return;
    }
    --d;
    for (int i = 0; i < a[d].width; ++i) {
        double coeff = a[d].weight[i];
        if (coeff != 0) interpolate(f, a, d, pos + a[d].offset[i], w * coeff, out);
    }
}

// A 2 by 2 table has just one interpolation cell. There are no
// interior knots, including at order 3. Load each corner once per
// batch, in the same order as the general tensor product evaluator.
static bool unit_plane(const Function *f, const double *const *in, int count, double *out, int stride)
{
    if (f->inputs != 2 || f->size[0] != 2 || f->size[1] != 2) return false;
    for (int j = 0; j < 4; ++j)
        if (f->domain[j] != (j & 1) || f->encode[j] != (j & 1)) return false;
    for (int j = 0; j < 2 * f->outputs; ++j)
        if (f->decode[j] != (j & 1) || f->range[j] != (j & 1)) return false;
    double max = (double)((UINT64_C(1) << f->bits) - 1);
    for (int j = 0; j < f->outputs; ++j) {
        double a = sample(f, j), b = sample(f, j + f->outputs);
        double c = sample(f, j + 2 * f->outputs), d = sample(f, j + 3 * f->outputs);
        for (int i = 0; i < count; ++i) {
            double x = clamp(in[0][i], f->domain), y = clamp(in[1][i], f->domain + 2);
            double sum = (1 - y) * (1 - x) * a + (1 - y) * x * b;
            sum += y * (1 - x) * c;
            sum += y * x * d;
            out[i * stride + j] = clamp(sum / max, f->range + 2 * j);
        }
    }
    return true;
}

static bool sample_point(const Function *f, const double *const *in, int i, double *out)
{
    Axis axes[CHANNELS];
    int d = 0, stride = f->outputs;
    size_t base = 0;
    for (int k = 0; k < f->inputs; ++k) {
        int last = f->size[k] - 1;
        if (!last) continue;
        const double *v = f->domain + 2 * k;
        double t = fraction(v, clamp(in[k][i], v));
        double x = lerp(f->encode + 2 * k, t);
        x = fmax(0, fmin(x, last));
        int lo = (int)x;
        t = x - lo;
        if (t == 0) base += (size_t)lo * stride;
        else {
            Axis *a = axes + d++;
            a->offset[0] = (size_t)lo * stride;
            a->offset[1] = (size_t)(lo + 1) * stride;
            if (f->order == 3 && last > 1) {
                // Cardinal cubic interpolation, extending endpoints by
                // replication. The middle two samples bracket x.
                a->width = 4;
                a->offset[2] = lo ? a->offset[0] - stride : a->offset[0];
                a->offset[3] = lo + 1 < last ? a->offset[1] + stride : a->offset[1];
                a->weight[0] = 1 + t * t * (1.5 * t - 2.5);
                a->weight[1] = t * (0.5 + t * (2 - 1.5 * t));
                a->weight[2] = -0.5 * t * (1 - t) * (1 - t);
                a->weight[3] = -0.5 * t * t * (1 - t);
            } else {
                a->width = 2;
                a->weight[0] = 1 - t;
                a->weight[1] = t;
            }
        }
        stride *= f->size[k];
    }
    double sums[CHANNELS] = {0};
    interpolate(f, axes, d, base, 1, sums);
    double max = (double)((UINT64_C(1) << f->bits) - 1);
    for (int j = 0; j < f->outputs; ++j) {
        const double *dec = f->decode + 2 * j;
        double t = sums[j] / max;
        double val = t >= 0 && t <= 1 ? lerp(dec, t) : dec[0] + t * (dec[1] - dec[0]);
        if (!isfinite(val)) return false;
        out[j] = clamp(val, f->range + 2 * j);
    }
    return true;
}

static bool batch(const Function *f, Registers *bank, const double *const *in, int count, double *out, int stride);

static bool stitch_batch(const Function *f, Registers *bank, const double *in, int count, double *out, int stride)
{
    double mapped[FUNC_LANES];
    int first = 0, piece = -1;
    for (int i = 0; i <= count; ++i) {
        int lo = 0, hi = f->pieces;
        double x = i == count ? 0 : clamp(in[i], f->domain);
        while (lo + 1 < hi) {
            int mid = (lo + hi) / 2;
            if (x < f->bounds[mid]) hi = mid;
            else lo = mid;
        }
        if (i && (piece != lo || i == count)) {
            const double *u = mapped + first;
            if (!batch(f->children[piece], bank, &u, i - first, out + first * stride, stride)) return false;
            first = i;
        }
        if (i < count) {
            piece = lo;
            mapped[i] = lerp(f->encode + 2 * lo, fraction(f->bounds + lo, x));
        }
    }
    for (int i = 0; i < count; ++i)
        for (int j = 0; j < f->outputs; ++j) out[i * stride + j] = clamp(out[i * stride + j], f->range + 2 * j);
    return true;
}

// Run an already seeded tape, returning the number of packed
// output samples. A nonzero cut also fills the original-to-dense map.
static int tape_run(const Function *f, Registers *bank, int count, int cut, int *map)
{
    // Evaluate a one-input projection once per run of bit-identical
    // inputs. All other live-in registers hold literal constants.
    int unique = count;
    if (cut) {
        if (!run(f->code, cut, bank, count, bank + f->regs)) return 0;
        double *key = bank[f->key].data.f;
        unique = 1;
        map[0] = 0;
        for (int i = 1; i < count; ++i) {
            if (memcmp(key + unique - 1, key + i, sizeof(double))) key[unique++] = key[i];
            map[i] = unique - 1;
        }
    }
    if (!run(f->code + cut, f->length - cut, bank, unique, bank + f->regs)) return 0;
    return unique;
}

static bool batch(const Function *f, Registers *bank, const double *const *in, int count, double *out, int stride)
{
    switch (f->kind) {
    case COMPONENTS:
        for (int j = 0; j < f->pieces; ++j)
            if (!batch(f->children[j], bank, in, count, out + j, stride)) return false;
        return true;
    case STITCHING: return stitch_batch(f, bank, in[0], count, out, stride);
    case SAMPLED:
        if (unit_plane(f, in, count, out, stride)) return true;
        for (int i = 0; i < count; ++i)
            if (!sample_point(f, in, i, out + i * stride)) return false;
        return true;
    case EXPONENTIAL:
        for (int i = 0; i < count; ++i) {
            double x = clamp(in[0][i], f->domain);
            double t = f->power == 1 ? x : pow(x, f->power);
            for (int j = 0; j < f->outputs; ++j) {
                double y = f->c0[j] + t * (f->c1[j] - f->c0[j]);
                if (!isfinite(y)) return false;
                out[i * stride + j] = clamp(y, f->range + 2 * j);
            }
        }
        return true;
    case TAPE:
    case DYNAMIC: break;
    }
    for (int j = 0; j < f->inputs; ++j)
        for (int i = 0; i < count; ++i) bank[j].data.f[i] = clamp(in[j][i], f->domain + 2 * j);
    if (f->kind == DYNAMIC) {
        for (int i = 0; i < count; ++i)
            if (!interpret(f, bank, i, out + i * stride)) return false;
        return true;
    }
    int map[FUNC_LANES], cut = count >= 16 ? f->cut : 0;
    int unique = tape_run(f, bank, count, cut, map);
    if (!unique) return false;
    if (cut && f->outputs == 3 && stride == 3 && unique <= count / 2) {
        // Clamp and validate each distinct projection only once.
        double colors[FUNC_LANES][3];
        for (int i = 0; i < unique; ++i) {
            for (int j = 0; j < 3; ++j) {
                double v = bank[f->out[j]].data.f[i];
                if (!isfinite(v)) return false;
                colors[i][j] = clamp(v, f->range + 2 * j);
            }
        }
        for (int i = 0; i < count; ++i) memcpy(out + 3 * i, colors[map[i]], sizeof *colors);
        return true;
    }
    for (int i = 0; i < count; ++i)
        for (int j = 0; j < f->outputs; ++j) {
            double v = bank[f->out[j]].data.f[cut ? map[i] : i];
            if (!isfinite(v)) return false;
            out[i * stride + j] = clamp(v, f->range + 2 * j);
        }
    return true;
}

static bool evaluate_n(const Function *f, Registers *bank, const double *const *in, int count, double *out)
{
    if (!f || !bank || count < 0 || count > FUNC_LANES) return false;
    if (!count) return true;
    if (!in || !out) return false;
    for (int j = 0; j < f->inputs; ++j) {
        if (!in[j]) return false;
        for (int i = 0; i < count; ++i)
            if (!isfinite(in[j][i])) return false;
    }
    return batch(f, bank, in, count, out, f->outputs);
}

bool evaluate(const Function *f, Registers *bank, const double *x, const double *y, int count, double (*rgb)[3])
{
    const double *in[] = {x, y};
    return f && f->inputs <= 2 && f->outputs == 3 && evaluate_n(f, bank, in, count, (double *)rgb);
}

#ifdef SHORT_CHAINS
// Independent register banks retain all live variables across a
// packet boundary. Dispatch the expensive masked rounds once across
// the whole row fragment. Ordinary operators, including odd reductions,
// keep their original group size, register layout and evaluation order.
static bool strip(const Function *f, Registers *bank, const double *x, const double *y, int n, float (*out)[4])
{
    int groups = (n + FUNC_LANES - 1) / FUNC_LANES;
    for (int i = 0; i < n; ++i) {
        Registers *r = bank + (i / FUNC_LANES) * f->regs;
        r[0].data.f[i % FUNC_LANES] = clamp(x[i], f->domain);
        r[1].data.f[i % FUNC_LANES] = clamp(y[i], f->domain + 2);
    }
    for (int pc = 0; pc < f->length;) {
        int start = pc;
        while (pc < f->length && (f->code[pc].op != CHAIN || f->code[pc].imm.chain->arithmetic != MASKED)) ++pc;
        if (pc > start) {
            for (int g = 0; g < groups; ++g) {
                int k = n - g * FUNC_LANES;
                if (k > FUNC_LANES) k = FUNC_LANES;
                if (!run(f->code + start, pc - start, bank + g * f->regs, k, NULL)) return false;
            }
        }
        if (pc < f->length) chain_run(f->code + pc++, bank, n, f->regs);
    }
    for (int i = 0; i < n; ++i) {
        Registers *r = bank + (i / FUNC_LANES) * f->regs;
        for (int j = 0; j < 3; ++j) {
            double v = r[f->out[j]].data.f[i % FUNC_LANES];
            if (!isfinite(v)) return false;
            out[i][j] = (float)clamp(v, f->range + 2 * j);
        }
        out[i][3] = 1;
    }
    return true;
}
#endif

// Only the shading caller knows the device and local transforms. Use
// its final, rounded coordinates directly, including in wide batches.
bool function_row(const Function *f, Registers *bank, const double *u, const double *v, int count, float (*out)[4])
{
    if (!f || f->inputs != 2 || f->outputs != 3 || !bank || !out || !u || !v || count <= 0) return false;
    if (f->kind != TAPE) {
        double rgb[FUNC_LANES][3];
        for (int i = 0; i < count;) {
            int n = count - i < FUNC_LANES ? count - i : FUNC_LANES;
            const double *in[] = {u + i, v + i};
            if (!batch(f, bank, in, n, (double *)rgb, 3)) return false;
            for (int j = 0; j < n; ++j) {
                for (int k = 0; k < 3; ++k) out[i + j][k] = (float)clamp(rgb[j][k], (double[]){0, 1});
                out[i + j][3] = 1;
            }
            i += n;
        }
        return true;
    }
    for (int j = 0; j < 3; ++j)
        if (f->range[2 * j] < 0 || f->range[2 * j + 1] > 1) return false;
#ifdef SHORT_CHAINS
    if (f->wide && count > FUNC_LANES && count <= STRIP_BANKS * FUNC_LANES) return strip(f, bank, u, v, count, out);
#endif
    double *sx = bank[0].data.f, *sy = bank[1].data.f;
    while (count > 0) {
        int n = count < FUNC_LANES ? count : FUNC_LANES;
        for (int i = 0; i < n; ++i) {
            sx[i] = clamp(u[i], f->domain);
            sy[i] = clamp(v[i], f->domain + 2);
        }
        // Convert once per distinct result, directly to the compositor's
        // four-float pixel. Only the repeated palette needs a copy.
        int index[FUNC_LANES], cut = n >= 16 ? f->cut : 0;
        int unique = tape_run(f, bank, n, cut, index);
        if (!unique) return false;
        float palette[FUNC_LANES][4];
        float (*dst)[4] = unique < n ? palette : out;
        for (int i = 0; i < unique; ++i) {
            for (int j = 0; j < 3; ++j) {
                double z = bank[f->out[j]].data.f[i];
                if (!isfinite(z)) return false;
                dst[i][j] = (float)clamp(z, f->range + 2 * j);
            }
            dst[i][3] = 1;
        }
        if (unique < n)
            for (int i = 0; i < n; ++i) memcpy(out + i, palette + index[i], sizeof *out);
        out += n;
        u += n;
        v += n;
        count -= n;
    }
    return true;
}

#undef A
#undef B
#undef U
#undef V
