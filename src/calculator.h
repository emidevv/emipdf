// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "lex.h"
#include <string.h>

// Calculator functions (ISO 32000-1, 7.10.5): the operators, and programs
// that are run for one point at a time. func.c translates the same programs
// for many points at once, and computes with the same operators.

// ---- Programs -----------------------------------------------------------

typedef enum {
    PS_BAD,
    PS_NUMBER,
    PS_UNLESS,  // take a condition, and go on at `to` if it is false
    PS_JUMP,
    PS_ABS,
    PS_ADD,
    PS_AND,
    PS_ATAN,
    PS_BITSHIFT,
    PS_CEILING,
    PS_COPY,
    PS_COS,
    PS_CVI,
    PS_CVR,
    PS_DIV,
    PS_DUP,
    PS_EQ,
    PS_EXCH,
    PS_EXP,
    PS_FALSE,
    PS_FLOOR,
    PS_GE,
    PS_GT,
    PS_IDIV,
    PS_INDEX,
    PS_LE,
    PS_LN,
    PS_LOG,
    PS_LT,
    PS_MOD,
    PS_MUL,
    PS_NE,
    PS_NEG,
    PS_NOT,
    PS_OR,
    PS_POP,
    PS_ROLL,
    PS_ROUND,
    PS_SIN,
    PS_SQRT,
    PS_SUB,
    PS_TRUE,
    PS_TRUNCATE,
    PS_XOR,
    PS_WORDS
} Word;
typedef struct {
    uint8_t op;  // a Word
    int to;
    double num;
} Step;
enum { CALC_STACK = 128 };  // numbers that a program can hold

Word calc_operator(Bytes name);  // PS_BAD for any other name
// Append the steps of a program. What follows its last brace is ignored.
bool calc_parse(Buffer *steps, Bytes text);
// Run the steps from one up to another. The m inputs are the bottom of the
// stack, and the n values on its top are the result. False for a program
// that breaks the rules of the stack.
bool calc_run(const Step *code, int from, int to, const double *in, int m, double *out, int n);

// Where a calculator changes its course. Every comparison and every rounding
// is a place where the result can jump. While probing, each number carries
// its derivative, so the input at which the operands meet is known from a
// sample at some distance, however narrow the interval between two of them.
typedef struct {
    double at, reach, *hit;
    int n, cap;
} Probe;
bool calc_probe(const Step *code, int steps, double in, double *out, int n, Probe *p);

// ---- Operators ----------------------------------------------------------
//
// A number is a double, and an integer is one without a fraction. No operand
// is an error: where the language wants an integer the fraction is cut off,
// a word is the last 32 bits of it, and the quotient and the remainder of a
// division by zero are zero. A truth value counts as one or zero in
// arithmetic. The quotient of a number and zero, and all else that the
// language leaves open, is what IEEE 754 makes of it. Only there the sign of
// a zero matters, which a translation can lose. Less is not at least, and
// greater is not at most, also for a result that is not a number, as of 0/0:
// so `ge not` always means `lt`.

static inline double calc_limit(double v, double lo, double hi)
{
    return v > lo ? v < hi ? v : hi : lo;  // a NaN gives lo
}

// Adding zero takes the sign from a zero, which an integer does not have.
static inline double calc_whole(double x) { return trunc(x) + 0.; }

static inline int32_t calc_integer(double x) { return (int32_t)calc_limit(x, INT32_MIN, INT32_MAX); }

// The sum has the integer in the last bits of its mantissa.
static inline uint32_t calc_bits(double x)
{
    double v = trunc(calc_limit(x, -0x1p51, 0x1p51)) + 0x1.8p52;
    uint64_t bits;
    memcpy(&bits, &v, sizeof bits);
    return (uint32_t)bits;
}

static inline double calc_signed(uint32_t x) { return (int32_t)x; }

static inline double calc_divide(double x, double y)
{
    y = trunc(y);
    x = trunc(trunc(x) / y) + 0.;
    return fabs(y) > 0 ? x : 0;
}

static inline double calc_modulo(double x, double y)
{
    y = trunc(y);
    return fabs(y) > 0 ? fmod(trunc(x), y) + 0. : 0;
}

// A right shift brings zeros in from the left.
static inline double calc_shift(double x, double count)
{
    uint32_t v = calc_bits(x);
    int k = calc_integer(count);
    return k < -31 || k > 31 ? 0 : calc_signed(k < 0 ? v >> -k : v << k);
}

static inline bool calc_less(double x, double y) { return !(x >= y); }

static inline double calc_power(double x, double y) { return y == 2 ? x * x : pow(x, y); }

static inline double calc_round(double x)
{
    double lo = floor(x);
    return x - lo >= 0.5 ? lo + 1 : lo;
}

#define CALC_DEGREE (3.14159265358979323846 / 180)

static inline double calc_atan(double y, double x)
{
    double degrees = atan2(y, x) * (180. / 3.14159265358979323846);
    if (degrees < 0) degrees += 360;
    return degrees == 360 ? nextafter(360., 0.) : degrees;
}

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
static inline double calc_sine(double t, bool cosine)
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

// Write x = m * 2^e with 1/sqrt(2) <= m <= sqrt(2), given the bits of a
// positive normal number. The reduced argument t then has |t| < .172 and the
// remainder after t^21 in 2*atanh(t) is bounded by
// 2*.172^23/(23*(1-.172^2)) < 3e-19. Evaluate the two halves in parallel.
// Split ln(2) so e*high is exact.
#define LOG_KERNEL(name, type, word)                                                     \
    static inline type name(word bits)                                                   \
    {                                                                                    \
        word k = (bits + UINT64_C(0x95f619980c433)) >> 52;                               \
        word mantissa = bits - (k << 52) + UINT64_C(0x3ff0000000000000);                 \
        word encoded = k | UINT64_C(0x4330000000000000);                                 \
        type m, e;                                                                       \
        memcpy(&e, &encoded, sizeof e);                                                  \
        memcpy(&m, &mantissa, sizeof m);                                                 \
        e -= 0x1p52 + 1023.;                                                             \
        type t = (m - 1.) / (m + 1.);                                                    \
        type q = t * t, z = q * q;                                                       \
        type a = 1. / 17. + z * (1. / 21.);                                              \
        type b = 1. / 15. + z * (1. / 19.);                                              \
        a = 1. / 13. + z * a;                                                            \
        b = 1. / 11. + z * b;                                                            \
        a = 1. / 9. + z * a;                                                             \
        b = 1. / 7. + z * b;                                                             \
        a = 1. / 5. + z * a;                                                             \
        b = 1. / 3. + z * b;                                                             \
        type tail = e * 1.90821492927058770002e-10 + (2 * t * q) * (b + q * a);          \
        return e * 0x1.62e42fee00000p-1 + (2 * t + tail);                                \
    }

LOG_KERNEL(log_scalar, double, uint64_t)

static inline double calc_log(double x)
{
    uint64_t bits;
    memcpy(&bits, &x, sizeof bits);
    return x > 0 && isnormal(x) ? log_scalar(bits) : log(x);
}
