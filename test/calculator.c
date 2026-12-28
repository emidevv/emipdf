// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Random calculator programs. What func.c makes of a program has to give the
// same numbers as the interpreter in calculator.c, at every point.
#include "calculator.h"
#include "func.h"
#include "memory.h"
#include <stdio.h>
#include <stdlib.h>

enum { DEEPEST = 24, ROOM = 1 << 18, INPUTS = 5, OUTPUTS = 5, POINTS = 5 * FUNC_LANES + 77 };

static uint32_t seed = 1;
static unsigned pick(unsigned n)
{
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed % n;
}
static bool chance(unsigned percent) { return pick(100) < percent; }

// The program so far, and which kinds of value it leaves: 't' for a truth value.
typedef struct {
    char text[ROOM];
    size_t len;
    char kind[DEEPEST + 8];
    int top;
    bool finite;  // no operator that has no result for some operands
    bool orbit;
} Program;

static void say(Program *p, const char *word)
{
    size_t n = strlen(word);
    if (p->len + n + 2 >= ROOM) return;
    memcpy(p->text + p->len, word, n);
    p->len += n;
    p->text[p->len++] = chance(97) ? ' ' : '\n';
    p->text[p->len] = 0;
}

static void push(Program *p, char kind, const char *word)
{
    say(p, word);
    p->kind[p->top++] = kind;
}

static void number(Program *p)
{
    static const char *const special[] = {"0",     "1",    "2",     "-1",    ".5",         "-.5",         "255",
                                          "65535", "4093", "65536", "100000", "2147483647", "-2147483648", "4294967295",
                                          "360",   "90",   "-0.0",  "1000.", "0.000001",   "123456789012", "+3"};
    char s[40];
    switch (pick(5)) {
    case 0: snprintf(s, sizeof s, "%s", special[pick(sizeof special / sizeof *special)]); break;
    case 1: snprintf(s, sizeof s, "%d", (int)pick(17) - 4); break;
    case 2: snprintf(s, sizeof s, "%u", pick(70000)); break;
    case 3: snprintf(s, sizeof s, "%.4f", pick(100000) / 10000. - 3); break;
    default: snprintf(s, sizeof s, "%.7f", pick(1000000) / 1000000.);
    }
    push(p, 'n', s);
}

static bool numeric(const Program *p, int n)
{
    if (p->top < n) return false;
    for (int i = 1; i <= n; ++i)
        if (p->kind[p->top - i] != 'n' && !chance(4)) return false;
    return true;
}

static void operation(Program *p, int depth);

// Leave exactly what `kind` and `top` say.
static void restore(Program *p, const char *kind, int top)
{
    int same = 0;
    while (same < top && same < p->top && p->kind[same] == kind[same]) ++same;
    while (p->top > same) {
        if (p->top - 2 >= same && numeric(p, 2) && chance(60)) {
            say(p, chance(50) ? "add" : "sub");
            p->kind[p->top - 2] = 'n';
        } else say(p, "pop");
        --p->top;
    }
    while (p->top < top) {
        if (kind[p->top] == 't') push(p, 't', chance(50) ? "true" : "false");
        else number(p);
    }
}

static void arm(Program *p, const char *kind, int top, int depth)
{
    say(p, "{");
    int n = (int)pick(7);
    for (int i = 0; i < n; ++i) operation(p, depth + 1);
    if (chance(98)) restore(p, kind, top);
    say(p, "}");
}

static void branch(Program *p, int depth)
{
    if (p->kind[p->top - 1] != 't' && chance(95)) {
        if (!numeric(p, 2)) return;
        static const char *const test[] = {"lt", "le", "gt", "ge", "eq", "ne"};
        say(p, test[pick(6)]);
        --p->top;
    }
    --p->top;
    char before[DEEPEST + 8], after[DEEPEST + 8];
    int top = p->top, to = top;
    memcpy(before, p->kind, sizeof before);
    memcpy(after, p->kind, sizeof after);
    if (chance(50)) {
        if (to && chance(30)) --to;
        while (to < DEEPEST && chance(40)) after[to++] = chance(80) ? 'n' : 't';
        arm(p, after, to, depth);
        memcpy(p->kind, before, sizeof before);
        p->top = top;
        arm(p, after, to, depth);
        say(p, "ifelse");
    } else {
        arm(p, before, top, depth);
        say(p, "if");
        memcpy(after, before, sizeof after);
    }
    memcpy(p->kind, after, sizeof after);
    p->top = to;
}

static void operation(Program *p, int depth)
{
    static const char *const one[] = {"abs", "neg", "ceiling", "floor", "round", "truncate", "cvi", "cvr", "sin", "cos"};
    static const char *const partial[] = {"sqrt", "ln", "log"};
    static const char *const two[] = {"add", "sub", "mul", "add", "sub", "mul", "idiv", "mod"};
    static const char *const words[] = {"and", "or", "xor", "bitshift"};
    static const char *const test[] = {"lt", "le", "gt", "ge", "eq", "ne"};
    static const char *const logic[] = {"and", "or", "xor"};
    char s[40];
    if (p->top >= DEEPEST) {
        say(p, "pop");
        --p->top;
        return;
    }
    switch (pick(16)) {
    case 0:
    case 1: number(p); break;
    case 2:
    case 3:
        if (numeric(p, 1)) {
            say(p, !p->finite && chance(20) ? partial[pick(3)] : one[pick(10)]);
            p->kind[p->top - 1] = 'n';
        }
        break;
    case 4:
    case 5:
    case 6:
        if (numeric(p, 2)) {
            say(p, !p->finite && chance(15) ? (chance(60) ? "div" : chance(50) ? "atan" : "exp") : two[pick(8)]);
            p->kind[--p->top - 1] = 'n';
        } else number(p);
        break;
    case 7:
        if (numeric(p, 2)) {
            say(p, words[pick(4)]);
            p->kind[--p->top - 1] = 'n';
        }
        break;
    case 8:
        if (numeric(p, 2)) {
            say(p, test[pick(6)]);
            p->kind[--p->top - 1] = 't';
        }
        break;
    case 9:
        if (p->top > 1 && p->kind[p->top - 1] == 't' && p->kind[p->top - 2] == 't') {
            say(p, logic[pick(3)]);
            --p->top;
        } else if (p->top && p->kind[p->top - 1] == (p->finite ? 't' : 'n')) say(p, "not");
        break;
    case 10:
        if (p->top) push(p, p->kind[p->top - 1], "dup");
        break;
    case 11:
        if (p->top > 1) {
            say(p, "exch");
            char t = p->kind[p->top - 1];
            p->kind[p->top - 1] = p->kind[p->top - 2];
            p->kind[p->top - 2] = t;
        }
        break;
    case 12:
        if (p->top) {
            unsigned k = pick((unsigned)p->top);
            snprintf(s, sizeof s, "%u index", k);
            push(p, p->kind[p->top - 1 - (int)k], s);
        }
        break;
    case 13: {
        int n = (int)pick((unsigned)p->top + 1), j = (int)pick(9) - 4;
        snprintf(s, sizeof s, "%d %d roll", n, j);
        say(p, s);
        if (n) {
            char t[DEEPEST + 8];
            memcpy(t, p->kind + p->top - n, (size_t)n);
            for (int i = 0; i < n; ++i) p->kind[p->top - n + ((i + j) % n + n) % n] = t[i];
        }
        break;
    }
    case 14:
        if (p->top && p->top + 3 < DEEPEST) {
            int n = (int)pick((unsigned)(p->top < 3 ? p->top : 3) + 1);
            snprintf(s, sizeof s, "%d copy", n);
            say(p, s);
            memcpy(p->kind + p->top, p->kind + p->top - n, (size_t)n);
            p->top += n;
        } else if (p->top) {
            say(p, "pop");
            --p->top;
        }
        break;
    default:
        if (p->top && depth < 4) branch(p, depth);
    }
}

// The same step many times, with other numbers in it each time or not.
static void loop(Program *p)
{
    char kind[DEEPEST + 8];
    int top = p->top;
    memcpy(kind, p->kind, sizeof kind);
    size_t start = p->len;
    int n = 1 + (int)pick(8), times = 20 + (int)pick(60), change = (int)pick(3);
    for (int i = 0; i < n; ++i) operation(p, 1);
    restore(p, kind, top);
    size_t len = p->len - start;
    uint32_t next = seed;
    for (int k = 1; k < times && p->len + len < ROOM - 4096; ++k) {
        const char *from = p->text + start;
        for (size_t i = 0; i < len;) {
            const char *q = from + i;
            size_t word = strcspn(q, " \n") + 1;
            bool fraction = memchr(q, '.', word) != NULL && *q != '+' && *q != '-';
            if (change && fraction && (change == 1 || k % 3 == 0)) {
                char s[40];
                snprintf(s, sizeof s, "%.6f", pick(1000000) / 1000000. * (1 + k * .1));
                say(p, s);
            } else {
                memcpy(p->text + p->len, q, word);
                p->len += word;
            }
            i += word;
        }
        p->text[p->len] = 0;
    }
    seed = next ^ (uint32_t)p->len;
    if (!seed) seed = 1;
}

static unsigned key(void)
{
    static const unsigned mask[] = {1, 7, 255, 1023, 4095, 65535, 1u << 20, 0x7fffffff};
    unsigned m = mask[pick(8)];
    return chance(30) ? m : pick(1u << 31) & m;
}

// Rounds on a few whole numbers, as in ciphers, hashes and random generators, with a key for each round or without.
static void cipher(Program *p)
{
    static const char names[] = "KSBD", *const form[] = {
        "dup mul", "dup K mul add", "K mul", "K add", "K sub", "K xor", "K and", "K or",
        "K mod", "K idiv", "S bitshift", "-S bitshift", "dup S bitshift xor", "dup -S bitshift xor",
        "dup S bitshift exch -B bitshift or", "dup K ge {K sub} if", "dup K gt {K sub} if",
        "dup K lt {K add} if", "dup 2 mod 0 eq {K add} {K xor} ifelse", "neg", "abs", "not",
        "dup 1 and 1 eq {-1 bitshift K xor} {-1 bitshift} ifelse", "dup dup dup mul mul exch K mul add D idiv",
        // From here on with two words.
        "exch", "1 index add", "1 index xor", "1 index sub", "1 index mul", "1 index and", "1 index -S bitshift xor",
        "2 copy gt {exch} if", "2 copy lt {1 index sub} {exch} ifelse", "exch 1 index mul K add"};
    enum { FORMS = sizeof form / sizeof *form, PAIRS = 24 };
    struct {
        unsigned form, number, shift, back, divisor;
        bool changes;
    } item[8];
    char s[200];
    if (!p->top) number(p);
    const int width = 1 + (int)pick(p->top < 3 ? (unsigned)p->top : 3), items = 1 + (int)pick(7), rounds = 1 + (int)pick(80);
    const unsigned mask[] = {255, 4095, 65535, 250, 4093, 65521, 32767, 1};
    for (int i = 0; i < width; ++i) {
        unsigned m = mask[pick(7)];
        snprintf(s, sizeof s, "%s %u %s %d 1 roll", chance(80) ? "cvi abs" : "cvi", m, m & (m + 1) ? "mod" : "and", width);
        say(p, s);
        p->kind[p->top - 1 - i] = 'n';
    }
    for (int i = 0; i < items; ++i) {
        item[i].form = pick(width > 1 ? FORMS : PAIRS);
        item[i].shift = 1 + pick(chance(90) ? 15 : 33);
        item[i].back = chance(50) ? 16 - item[i].shift % 16 : 1 + pick(15);
        item[i].divisor = 1 + pick(300);
        item[i].number = key();
        item[i].changes = chance(40);
    }
    const unsigned last = mask[pick(8)];
    const char *const bound = last & (last + 1) ? "mod" : "and";
    for (int k = 0; k < rounds && p->len < ROOM - 4096; ++k) {
        for (int i = 0; i < items; ++i) {
            if (item[i].changes) item[i].number = pick(item[i].number + 1);
            int n = 0;
            for (const char *q = form[item[i].form]; *q; ++q) {
                const unsigned v[] = {item[i].number, item[i].shift, item[i].back, item[i].divisor};
                const char *which = strchr(names, *q);
                if (which) n += snprintf(s + n, sizeof s - (size_t)n, "%u", v[which - names]);
                else s[n++] = *q;
            }
            s[n] = 0;
            say(p, s);
        }
        if (width > 1) {
            snprintf(s, sizeof s, "%d %d roll", width, chance(50) ? 1 : -1);
            if (!k || chance(98)) say(p, s);
        }
        if (last > 1) {
            snprintf(s, sizeof s, "%u %s", last, bound);
            say(p, s);
        }
    }
    if (chance(50)) say(p, "65535 div");
}

// A map that takes many points to a cycle, with traps on the way, a counter
// and a flag, on the stack  a b flag count x y.
static void orbit(Program *p)
{
    static const char *const guard[] = {
        "2 copy dup mul exch dup mul add R lt", "1 index abs R lt 1 index abs R lt and", "dup abs R lt", "true",
        "2 copy abs exch abs add R le", "3 index 1 eq {2 copy dup mul exch dup mul add R lt} {false} ifelse"};
    static const char *const map[] = {
        "2 copy mul 2 mul 3 1 roll dup mul exch dup mul exch sub 5 index add exch 4 index add",
        "2 copy mul F mul 3 1 roll dup mul exch dup mul exch sub 5 index add exch 4 index add",
        "2 copy 2 copy dup mul exch dup mul sub 3 mul 3 1 roll exch pop mul 3 1 roll exch pop dup dup mul mul F mul 4 index add",
        "W mul cos A mul exch W mul sin A mul 5 index add exch 4 index add",
        "exch dup 6 index abs exch div add 2 div exch F mul",
        "exch dup 1 exch sub mul A 2 add mul exch F mul 4 index add",
        "F mul exch F mul 5 index add",
        "abs sqrt exch abs sqrt 5 index F mul add exch 4 index add",
        "1 atan 90 div exch 1 atan 180 div 5 index add",
        "2 copy atan 360 div 3 1 roll dup mul exch dup mul add 1 add ln A mul 5 index add",
        "dup dup mul 1 add 1 exch div exch pop exch F mul 5 index add",
        "dup 0 lt {neg} if exch dup 0 lt {neg} if exch 2 copy mul 2 mul 3 1 roll dup mul exch dup mul exch sub 5 index add exch 4 index add",
        "dup dup mul M exp F mul 4 index add exch dup M exp F mul 5 index add exch"};
    static const char *const trap[] = {
        "2 copy W mul sin exch W mul sin mul .85 gt", "2 copy dup mul exch dup mul add T lt", "2 copy sub abs T lt",
        "2 index cvi M mod 0 eq", "1 index 10 mul floor cvi 2 mod 1 eq", "1 index A gt", "2 copy atan W 90 div mul sin .9 gt",
        "dup round 1 index sub abs T lt"};
    static const char *const action[] = {
        "3 -1 roll pop 10000 3 1 roll", "pop pop 100 100", "3 -1 roll M add 3 1 roll", "4 -1 roll pop 0 4 1 roll", "T add",
        "3 -1 roll pop 0 3 1 roll", "pop pop 0 0"};
    static const char *const finish[] = {
        "pop pop", "2 copy dup mul exch dup mul add 4 gt {pop pop 1} {pop pop 0} ifelse", "", ".3 gt exch -.2 lt",
        "exch 1 index 0 gt {exch} if pop 0 gt {1} {0} ifelse", "pop pop dup 10000 ge {pop 0 0 0} {sqrt 40 mul dup sin exch cos 1} ifelse",
        "floor exch floor"};
    enum { PARTS = 4, LONGEST = 2000 };
    char round[LONGEST];
    size_t n = 0;
    while (p->top < 2) number(p);
    say(p, chance(50) ? "1 0 3 index 3 index" : "1 0 0 0");
    memset(p->kind + p->top, 'n', 4);
    p->top += 4;
    const int phases = 1 + (int)pick(2);
    const unsigned a = pick(sizeof guard / sizeof *guard), b = pick(sizeof map / sizeof *map);
    for (int phase = 0; phase < phases; ++phase) {
        const char *part[3 * PARTS + 6];
        int parts = 0, traps = phase || phases == 1 ? (int)pick(PARTS) : 0;
        bool all = chance(60);
        part[parts++] = guard[a];
        part[parts++] = "{";
        part[parts++] = map[b];
        if (chance(80)) part[parts++] = "3 -1 roll 1 add 3 1 roll";
        if (!all) part[parts++] = "} if";
        for (int i = 0; i < traps; ++i) {
            part[parts++] = trap[pick(sizeof trap / sizeof *trap)];
            part[parts++] = "{";
            part[parts++] = action[pick(sizeof action / sizeof *action)];
            part[parts++] = "} if";
        }
        if (all) part[parts++] = "} if";
        n = 0;
        for (int i = 0; i < parts; ++i) {
            for (const char *q = part[i]; *q && n < LONGEST - 40; ++q) {
                const double t = pick(1 << 20) / (double)(1 << 20);
                double v;
                switch (*q) {
                case 'R': v = 4 * pow(10, 2 * t - 1); break;
                case 'T': v = pow(10, -4 * t); break;
                case 'F': v = 2.4 * t - 1.2; break;
                case 'A': v = 4 * t - 2; break;
                case 'W': v = floor(pow(10, 1 + 3.3 * t)); break;
                case 'M': v = 2 + (int)pick(6); break;
                default: round[n++] = *q; continue;
                }
                n += (size_t)snprintf(round + n, 24, "%.6g", v);
            }
            round[n++] = ' ';
        }
        round[n] = 0;
        for (int k = 50 + (int)pick(500); k && p->len < ROOM - 2 * LONGEST; --k) say(p, round);
    }
    say(p, finish[pick(sizeof finish / sizeof *finish)]);
}

// Exchange, repeat or lose a few bytes.
static void damage(Program *p)
{
    static const char bytes[] = "{} \n0123456789.-+%/()[]<>abcdefilnoprstuvx\0\377";
    for (int i = 1 + (int)pick(4); i; --i) {
        size_t at = pick((unsigned)p->len), n = pick(12);
        if (n > p->len - at) n = p->len - at;
        switch (pick(3)) {
        case 0: p->text[at] = bytes[pick(sizeof bytes)]; break;
        case 1:
            memmove(p->text + at, p->text + at + n, p->len - at - n);
            p->len -= n;
            break;
        default:
            if (p->len + n > ROOM) break;
            memmove(p->text + at + n, p->text + at, p->len - at);
            p->len += n;
        }
        if (!p->len) return;
    }
}

static int failures, translated, refused, unread, loops, broken, signs;

static void complain(const Program *p, const char *what, int lane)
{
    if (++failures > 3) return;
    fprintf(stderr, "%s, lane %d, %zu bytes:\n%.*s\n", what, lane, p->len, p->len < 3000 ? (int)p->len : 3000, p->text);
}

// Does a program divide by zero at this point, or ask for the angle of two
// zeros or for a power of zero? Then the sign of a zero can matter.
static bool open_case(const Buffer *steps, const double *in, int m)
{
    static const Step any[] = {{.op = PS_DUP}, {.op = PS_NUMBER}, {.op = PS_EQ}},
                      both[] = {{.op = PS_NUMBER, .num = 2}, {.op = PS_COPY}, {.op = PS_ABS}, {.op = PS_EXCH}, {.op = PS_ABS},
                                {.op = PS_ADD}, {.op = PS_NUMBER}, {.op = PS_EQ}},
                      base[] = {{.op = PS_NUMBER, .num = 1}, {.op = PS_INDEX}, {.op = PS_NUMBER}, {.op = PS_EQ}},
                      stop[] = {{.op = PS_NUMBER, .num = -1}, {.op = PS_INDEX}};
    enum { MOST = sizeof both / sizeof *both };
    const Step *step = (const void *)steps->data;
    const int count = (int)(steps->len / sizeof *step);
    int *place = mem_new((size_t)count + 1, sizeof *place), at = 0;
    Step *code = mem_new((size_t)count * (MOST + 4) + 1, sizeof *code);
    double out[1];
    if (!place || !code) abort();
    for (int i = 0; i < count; ++i) {
        const int op = step[i].op;
        const Step *test = op == PS_DIV ? any : op == PS_ATAN ? both : op == PS_EXP ? base : NULL;
        const int length = op == PS_DIV ? 3 : op == PS_ATAN ? MOST : 4;
        place[i] = at;
        if (test) {
            memcpy(code + at, test, (size_t)length * sizeof *code);
            at += length;
            code[at] = (Step){.op = PS_UNLESS, .to = -(at + 3)};
            memcpy(code + at + 1, stop, sizeof stop);
            at += 3;
        }
        code[at++] = step[i];
    }
    place[count] = at;
    for (int i = 0; i < at; ++i)
        if (code[i].op == PS_UNLESS || code[i].op == PS_JUMP) code[i].to = code[i].to < 0 ? -code[i].to : place[code[i].to];
    const bool all = calc_run(code, 0, at, in, m, out, 0);
    mem_free(place);
    mem_free(code);
    return !all;
}

static void compare(const Program *p, int m, int n)
{
    static double column[INPUTS][POINTS], out[POINTS * OUTPUTS], want[POINTS][OUTPUTS];
    const double *in[INPUTS];
    double domain[2 * INPUTS], range[2 * OUTPUTS];
    static const double span[][2] = {{0, 1}, {-2, 2}, {0, 255}, {0, 32767}, {-1000, 1000}, {0, 50000}};
    for (int k = 0; k < m; ++k) {
        memcpy(domain + 2 * k, span[p->orbit && chance(80) ? 1 : pick(6)], sizeof *span);
        bool whole = chance(30);
        for (int i = 0; i < POINTS; ++i) {
            double t = pick(1 << 20) / (double)(1 << 20);
            double v = domain[2 * k] + (chance(8) ? pick(3) / 2. : t * 1.02 - .01) * (domain[2 * k + 1] - domain[2 * k]);
            column[k][i] = whole ? floor(v) : v;
        }
        in[k] = column[k];
    }
    static const double limits[][2] = {{0, 1}, {-1e300, 1e300}, {-1e9, 1e9}, {-1, 1}};
    for (int k = 0; k < n; ++k) memcpy(range + 2 * k, limits[pick(4)], sizeof *limits);
    Bytes text = {(const Byte *)p->text, p->len};
    Buffer steps = {0};
    Function *f = function_compile_n(text, m, n, domain, range);
    if (!calc_parse(&steps, text)) {
        if (f) complain(p, "translated against the grammar", 0);
        ++unread;
        function_drop(f);
        discard(&steps);
        return;
    }
    int count = chance(80) ? FUNC_LANES : 1 + (int)pick(chance(50) ? 40 : POINTS);
    static double v[POINTS][INPUTS];
    bool ok[POINTS], all = true;
    for (int i = 0; i < count; ++i) {
        for (int k = 0; k < m; ++k) v[i][k] = calc_limit(column[k][i], domain[2 * k], domain[2 * k + 1]);
        ok[i] = calc_run((const Step *)(const void *)steps.data, 0, (int)(steps.len / sizeof(Step)), v[i], m, want[i], n);
        for (int k = 0; ok[i] && k < n; ++k) want[i][k] = calc_limit(want[i][k], range[2 * k], range[2 * k + 1]);
        all &= ok[i];
    }
    Registers *bank = registers_new(f);
    if (!f) {
        ++refused;
        discard(&steps);
        return;
    }
    if (!bank) complain(p, "no registers", 0);
    ++translated;
    broken += !all;
    bool done = bank && evaluate_n(f, bank, in, count, out, n);
    if (done != all) complain(p, all ? "not evaluated" : "evaluated against the rules", 0);
    for (int i = 0; done && i < count; ++i)
        for (int k = 0; k < n; ++k)
            if (ok[i] && out[i * n + k] != want[i][k]) {
                if (open_case(&steps, v[i], m)) {
                    ++signs;
                    break;
                }
                char what[100];
                snprintf(what, sizeof what, "output %d of %d is %.17g and not %.17g", k, n, out[i * n + k], want[i][k]);
                complain(p, what, i);
                done = false;
                break;
            }
    discard(&steps);
    registers_drop(bank);
    function_drop(f);
}

int main(int argc, char **argv)
{
    int count = argc > 1 ? atoi(argv[1]) : 6000;
    uint32_t first = argc > 2 ? (uint32_t)strtoul(argv[2], NULL, 0) : 1;
    unsigned orbits = argc > 3 ? (unsigned)atoi(argv[3]) : 2;
    static Program p;
    for (int i = 0; i < count && failures < 3; ++i) {
        seed = (first + (uint32_t)i) * 2654435761u | 1;
        for (int j = 0; j < 8; ++j) (void)pick(2);
        int m = 1 + (int)pick(INPUTS), n = 1 + (int)pick(OUTPUTS);
        p.len = 0;
        p.finite = chance(50);
        p.top = m;
        memset(p.kind, 'n', sizeof p.kind);
        say(&p, "{");
        p.orbit = chance(orbits);
        int parts = p.orbit ? 0 : 1 + (int)pick(4);
        for (int k = 0; k < parts; ++k) {
            int words = (int)pick(30);
            for (int j = 0; j < words; ++j) operation(&p, 0);
            if (chance(25)) {
                loop(&p);
                ++loops;
            }
            if (chance(25)) {
                cipher(&p);
                ++loops;
            }
        }
        if (p.orbit) {
            orbit(&p);
            ++loops;
        }
        while (p.top < n) number(&p);
        say(&p, "}");
        if (chance(15)) damage(&p);
        int before = failures;
        compare(&p, m, n);
        if (failures > before) fprintf(stderr, "seed %u\n", first + (uint32_t)i);
    }
    printf("%d programs translated, %d of them with a broken stack, %d refused, %d unreadable, %d loops, %d points with the sign "
           "of a zero\n", translated, broken, refused, unread, loops, signs);
    if (mem_used()) fprintf(stderr, "%zu bytes not freed\n", mem_used());
    return failures || mem_used();
}
