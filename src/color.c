// SPDX-License-Identifier: AGPL-3.0-or-later
#include "color.h"
#include "mark.h"
#include "tint.h"
#include <stdio.h>
#include <string.h>

typedef struct {
    double white[3], range[4], scale[3];
    double gamma[3], matrix[9];
} CIE;

// ICC tone curves, either piecewise linear table data or a parametric
// power function with a linear toe. These live in the scene arena.
typedef struct {
    const Byte *table;
    int count;
    double g, a, b, c, d, e, f;
} ToneCurve;

// ICC lut8Type and lut16Type use one curve per device component,
// a regular color lookup table, then three output curves in PCS order.
typedef struct {
    const uint16_t *input, *grid, *output;
    int ni, side, no;
    bool lab, wide;
} ProfileTable;

// Multilinear interpolation visits at most 2^8 vertices per tint.
#define MAX_INKS 8
typedef struct {
    double domain[MAX_INKS * 2], encode[MAX_INKS * 2], range[8];
    int size[MAX_INKS], channels;
    double *values;
} TintTable;

typedef struct {
    double input[2], from[4], to[4], range[8], power;
    int channels;
} TintRamp;

// What the programs of all spaces share: their registers, and the colours
// that they have made. Marks often have a few colours between them, and a
// program can take long for each.
enum { MADE = 4096, MADE_WAYS = 4, MADE_INKS = 4 };
typedef struct {
    const ColorModel *by;  // NULL if there is none here
    double v[MADE_INKS];
    Color color;
} Made;
typedef struct ColorWork {
    Registers *bank;
    int slots;
    Made made[MADE];
} ColorWork;

struct ColorModel {
    ColorModel *next, *chain;  // of all, and of those in the same slot
    const Byte *key;
    enum { INDEXED, TINT, LAB, CAL, PROFILE, CMYK, GENERAL } type;
    Tint tint;             // if it has a space, for PROFILE, CMYK and GENERAL
    int n, last, checked;  // 1 if it differs from the device, 2 if not
    int parts;             // that a tint has in its alternate space
    Color *palette;
    TintRamp ramp;
    CIE cie;
    ToneCurve *curves;
    ProfileTable *profile;
    ColorModel *alternate;
    TintTable *table;
    Function *fn;
    ColorWork *work;  // for a program
};

static inline double clip_value(double x, double lo, double hi) { return x < lo ? lo : x > hi ? hi : x; }

// Bradford adaptation and inverse coefficients tabulated by Bruce Lindbloom.
static void bradford(const double *v, double *out)
{
    out[0] = .8951 * v[0] + .2664 * v[1] - .1614 * v[2];
    out[1] = -.7502 * v[0] + 1.7135 * v[1] + .0367 * v[2];
    out[2] = .0389 * v[0] - .0685 * v[1] + 1.0296 * v[2];
}

static bool adapt(CIE *cie)
{
    double src[3], dst[3];
    bradford(cie->white, src);
    bradford((double[]){.95047, 1, 1.08883}, dst);
    for (int j = 0; j < 3; ++j) {
        if (src[j] < 1e-6) return false;
        cie->scale[j] = dst[j] / src[j];
    }
    return true;
}

static bool cie_init(CIE *lab, File *file, Obj d)
{
    Obj black = get(file, d, "BlackPoint");
    double pt[3] = {0};
    *lab = (CIE){0};
    lab_range(file, d, lab->range);
    if (!numbers(get(file, d, "WhitePoint"), lab->white, 3) ||
        !(lab->white[0] > 0 && lab->white[1] == 1 && lab->white[2] > 0) || lab->white[0] > 10 || lab->white[2] > 10 ||
        (black.kind && (!numbers(black, pt, 3) || pt[0] || pt[1] || pt[2])))
        return false;
    // The first colour of the space has zeros.
    if (lab->range[0] > 0 || lab->range[1] < 0 || lab->range[2] > 0 || lab->range[3] < 0) return false;
    return adapt(lab);
}

static bool calibrated(ColorModel *m, File *file, Obj d)
{
    CIE *c = &m->cie;
    if (!cie_init(c, file, d)) return false;
    c->gamma[0] = c->gamma[1] = c->gamma[2] = 1;
    Obj gamma = get(file, d, "Gamma");
    if (gamma.kind) {
        if (m->n == 3) {
            if (!numbers(gamma, c->gamma, 3)) return false;
        } else {
            if (gamma.kind != NUMBER) return false;
            c->gamma[0] = gamma.num;
        }
    }
    for (int j = 0; j < m->n; ++j)
        if (!(c->gamma[j] > 0 && c->gamma[j] <= 1024)) return false;
    if (m->n == 3) {
        Obj matrix = get(file, d, "Matrix");
        c->matrix[0] = c->matrix[4] = c->matrix[8] = 1;
        if (matrix.kind && !numbers(matrix, c->matrix, 9)) return false;
        for (int j = 0; j < 9; ++j)
            if (fabs(c->matrix[j]) > 1e4) return false;
    }
    return true;
}

// Inverse CIE Lab transform from ISO 32000-1, 8.6.5.4. The destination
// primaries and transfer characteristic follow IEC 61966-2-1 (sRGB).
static double cie(double x) { return x > 6. / 29 ? x * x * x : 108. / 841 * (x - 4. / 29); }

static double srgb(double x)
{
    x = clip_value(x, 0, 1);
    return x <= .0031308 ? 12.92 * x : 1.055 * pow(x, 1. / 2.4) - .055;
}

static Color from_xyz(const CIE *lab, const double xyz[3])
{
    // Adapt the source white to sRGB D65 in cone response coordinates.
    double lms[3];
    bradford(xyz, lms);
    double l = lms[0] * lab->scale[0], m = lms[1] * lab->scale[1], s = lms[2] * lab->scale[2];
    double X = .9869929 * l - .1470543 * m + .1599627 * s;
    double Y = .4323053 * l + .5183603 * m + .0492912 * s;
    double Z = -.0085287 * l + .0400428 * m + .9684867 * s;
    return (Color){srgb(3.2404542 * X - 1.5371385 * Y - .4985314 * Z), srgb(-.969266 * X + 1.8760108 * Y + .041556 * Z),
                   srgb(.0556434 * X - .2040259 * Y + 1.0572252 * Z)};
}

static Color lab_rgb(const CIE *lab, const double *v)
{
    double y = (clip_value(v[0], 0, 100) + 16) / 116;
    double a = clip_value(v[1], lab->range[0], lab->range[1]);
    double b = clip_value(v[2], lab->range[2], lab->range[3]);
    double xyz[3] = {lab->white[0] * cie(y + a / 500), cie(y), lab->white[2] * cie(y - b / 200)};
    return from_xyz(lab, xyz);
}

static unsigned be16(const Byte *p) { return ((unsigned)p[0] << 8) | p[1]; }
static uint32_t be32(const Byte *p) { return (be16(p) << 16) | be16(p + 2); }

static double fixed(const Byte *p)
{
    uint32_t v = be32(p);
    return (v >= 0x80000000u ? (double)v - 4294967296. : v) / 65536.;
}

static bool tone_curve(ToneCurve *curve, Arena *arena, Bytes tag)
{
    const Byte *p = tag.data;
    if (tag.len < 12) return false;
    *curve = (ToneCurve){.g = 1, .a = 1};
    if (!memcmp(p, "curv", 4)) {
        uint32_t n = be32(p + 8);
        if (n > 65536 || n > (tag.len - 12) / 2) return false;
        if (n == 1) curve->g = be16(p + 12) / 256.;
        if (n > 1) {
            Byte *table = take(arena, n, 2);
            if (!table) return false;
            memcpy(table, p + 12, 2 * n);
            curve->table = table;
            curve->count = (int)n;
        }
    } else if (!memcmp(p, "para", 4)) {
        unsigned type = be16(p + 8);
        static const int params[] = {1, 3, 4, 5, 7};
        if (type > 4 || tag.len < 12u + 4u * params[type]) return false;
        curve->g = fixed(p + 12);
        if (type) {
            curve->a = fixed(p + 16);
            curve->b = fixed(p + 20);
            if (curve->a <= 0) return false;
            curve->d = -curve->b / curve->a;
        }
        if (type == 2) curve->e = curve->f = fixed(p + 24);
        if (type >= 3) {
            curve->c = fixed(p + 24);
            curve->d = fixed(p + 28);
        }
        if (type == 4) {
            curve->e = fixed(p + 32);
            curve->f = fixed(p + 36);
        }
    } else return false;
    return curve->g > 0 && curve->g <= 32;
}

static bool lookup_table(ColorModel *m, Arena *arena, Bytes tag, bool lab)
{
    const Byte *p = tag.data;
    if (tag.len < 48 || p[8] != m->n || p[9] != 3 || p[10] < 2) return false;
    bool wide = !memcmp(p, "mft2", 4);
    if ((!wide && memcmp(p, "mft1", 4)) || (wide && tag.len < 52)) return false;
    int ni = wide ? be16(p + 48) : 256, no = wide ? be16(p + 50) : 256;
    if (ni < 2 || ni > 4096 || no < 2 || no > 4096) return false;
    size_t input = ni * m->n, cells = 3, start = wide ? 52 : 48;
    size_t limit = (tag.len - start) / (wide ? 2 : 1);
    for (int j = 0; j < m->n; ++j) {
        if (cells > limit / p[10]) return false;
        cells *= p[10];
    }
    size_t count = input + cells + 3 * no;
    if (count > limit) return false;
    ProfileTable *t = take(arena, 1, sizeof *t);
    uint16_t *values = take(arena, count, sizeof *values);
    if (!values || !t) return false;
    // The optional 3x3 matrix only acts on XYZ inputs. Our input is
    // a gray, RGB or CMYK device value.
    for (size_t j = 0; j < count; ++j) values[j] = wide ? be16(p + start + 2 * j) : 257 * p[start + j];
    *t = (ProfileTable){values, values + input, values + input + cells, ni, p[10], no, lab, wide};
    m->profile = t;
    return true;
}

static double lookup(const uint16_t *curve, int n, double x)
{
    double u = clip_value(x, 0, 1) * (n - 1);
    int i = (int)u;
    double a = curve[i];
    if (i + 1 < n) a += (curve[i + 1] - a) * (u - i);
    return a / 65535.;
}

static Color profile_rgb(const ColorModel *m, const double *v)
{
    const ProfileTable *t = m->profile;
    double f[4], pcs[3];
    int step[4], stride = 3, base = 0;
    // Unlike PDF sampled functions, ICC varies the last axis fastest.
    for (int j = m->n - 1; j >= 0; --j) {
        double u = lookup(t->input + j * t->ni, t->ni, v[j]) * (t->side - 1);
        int i = (int)u;
        if (i == t->side - 1) --i;
        base += i * stride;
        f[j] = u - i;
        step[j] = stride;
        stride *= t->side;
    }
    // Linear interpolation on gray or the first CMYK axis. In each
    // three-dimensional slice the order of the fractions identifies
    // a tetrahedron with four vertices on a monotone path through it.
    int start = m->n == 3 ? 0 : 1;
    for (int i = start + 1; i < m->n; ++i) {
        for (int j = i; j > start && f[j] > f[j - 1]; --j) {
            double a = f[j];
            f[j] = f[j - 1];
            f[j - 1] = a;
            int s = step[j];
            step[j] = step[j - 1];
            step[j - 1] = s;
        }
    }
    for (int k = 0; k < 3; ++k) {
        double sum = 0;
        for (int r = 0; r <= start; ++r) {
            const uint16_t *p = t->grid + base + k + r * step[0];
            double y = *p;
            for (int j = start; j < m->n; ++j) {
                y += f[j] * (p[step[j]] - *p);
                p += step[j];
            }
            sum += start ? y * (r ? f[0] : 1 - f[0]) : y;
        }
        pcs[k] = lookup(t->output + k * t->no, t->no, sum / 65535.);
    }
    // lut16Type uses the legacy 0xff00 encoding of Lab white.
    if (t->lab) {
        double k = t->wide ? 65535. / 65280 : 1;
        return lab_rgb(&m->cie, (double[]){100 * k * pcs[0], 255 * k * pcs[1] - 128, 255 * k * pcs[2] - 128});
    }
    for (int j = 0; j < 3; ++j) pcs[j] *= t->wide ? 65535. / 32768 : 255. / 128;
    return from_xyz(&m->cie, pcs);
}

// Use the relative colorimetric transform by default, falling back
// to A2B0 per ICC.1. Never silently substitute a matrix for a CLUT.
static bool profile_tags(ColorModel *m, Arena *arena, Bytes data)
{
    const Byte *p = data.data;
    const char *space = m->n == 1 ? "GRAY" : m->n == 3 ? "RGB " : "CMYK";
    if (data.len < 132 || be32(p) != data.len || memcmp(p + 36, "acsp", 4) || (p[8] != 2 && p[8] != 4) ||
        memcmp(p + 16, space, 4) ||
        (memcmp(p + 12, "mntr", 4) && memcmp(p + 12, "scnr", 4) && memcmp(p + 12, "prtr", 4)))
        return false;
    bool lab = !memcmp(p + 20, "Lab ", 4);
    if (!lab && memcmp(p + 20, "XYZ ", 4)) return false;
    uint32_t n = be32(p + 128);
    if (n > 1024 || n > (data.len - 132) / 12) return false;
    Bytes tags[9] = {0};
    static const char *const keys[] = {"rXYZ", "gXYZ", "bXYZ", "rTRC", "gTRC", "bTRC", "kTRC", "A2B0", "A2B1"};
    for (unsigned i = 0; i < n; ++i) {
        const Byte *t = p + 132 + i * 12;
        size_t off = be32(t + 4), size = be32(t + 8);
        if (off < 132 + 12 * n || off > data.len || size > data.len - off || !memcmp(t, "D2B", 3)) return false;
        for (int j = 0; j < 9; ++j)
            if (!memcmp(t, keys[j], 4)) {
                if (tags[j].data) return false;
                tags[j] = (Bytes){p + off, size};
            }
    }
    m->cie = (CIE){.white = {.9642, 1, .8249}, .range = {-128, 127, -128, 127}};
    if (!adapt(&m->cie)) return false;
    if (tags[8].data || tags[7].data) return lookup_table(m, arena, tags[8].data ? tags[8] : tags[7], lab);
    if (m->n == 4 || lab) return false;
    m->curves = take(arena, m->n, sizeof(ToneCurve));
    if (!m->curves) return false;
    if (m->n == 1) return tone_curve(m->curves, arena, tags[6]);
    for (int j = 0; j < 3; ++j) {
        if (tags[j].len < 20 || memcmp(tags[j].data, "XYZ ", 4) || !tone_curve(&m->curves[j], arena, tags[j + 3]))
            return false;
        for (int k = 0; k < 3; ++k) m->cie.matrix[j * 3 + k] = fixed(tags[j].data + 8 + k * 4);
    }
    return true;
}

static bool load_profile(ColorModel *m, Scene *s, Obj d)
{
    double n = get(s->file, d, "N").num;
    if (!s->file || !d.id || (n != 1 && n != 3 && n != 4)) return false;
    m->n = (int)n;
    Obj range = get(s->file, d, "Range");
    if (range.kind) {
        double v[8];
        if (!numbers(range, v, m->n * 2)) return false;
        for (int j = 0; j < m->n; ++j)
            if (v[j * 2] || v[j * 2 + 1] != 1) return false;
    }
    Buffer data = {0};
    bool ok = decode_front(s->file, d, &data, 4u << 20) && profile_tags(m, &s->arena, bytes(&data));
    discard(&data);
    return ok;
}

static double linearize(const ToneCurve *curve, double x)
{
    if (curve->table) {
        double t = x * (curve->count - 1);
        int i = (int)t;
        const Byte *p = curve->table + 2 * i;
        double a = be16(p);
        if (i + 1 < curve->count) a += (t - i) * (be16(p + 2) - a);
        return a / 65535.;
    }
    return x < curve->d ? curve->c * x + curve->f : pow(fmax(0, curve->a * x + curve->b), curve->g) + curve->e;
}

static Color calibrated_rgb(const ColorModel *m, const double *values)
{
    const CIE *c = &m->cie;
    double xyz[3] = {0};
    for (int j = 0; j < m->n; ++j) {
        double x = clip_value(values[j], 0, 1);
        double v = m->curves ? linearize(&m->curves[j], x) : pow(x, c->gamma[j]);
        const double *column = m->n == 1 ? c->white : c->matrix + j * 3;
        for (int i = 0; i < 3; ++i) xyz[i] += column[i] * v;
    }
    return from_xyz(c, xyz);
}

// Type 0 sample streams are packed most significant bit first across
// component and row boundaries. Decode endpoints are linear, but Range
// clipping must wait until after all interpolation.
double *mark_samples(File *file, Obj fn, Arena *arena, size_t count, int channels, const double *range)
{
    size_t bits;
    Obj order = get(file, fn, "Order");
    if (!file || !count || count > (1u << 18) || (channels != 1 && channels != 3 && channels != 4) ||
        (order.kind && order.num != 1) || !natural(get(file, fn, "BitsPerSample"), 32, &bits) ||
        !(bits == 1 || bits == 2 || bits == 4 || bits == 8 || bits == 12 || bits == 16 || bits == 24 || bits == 32))
        return NULL;
    double decode[8], scale[4];
    if (field(fn, "Decode").kind) {
        if (!numbers(get(file, fn, "Decode"), decode, 2 * channels)) return NULL;
    } else memcpy(decode, range, 2 * channels * sizeof(double));
    for (int j = 0; j < channels; ++j) {
        if (range[2 * j] > range[2 * j + 1] || fabs(decode[2 * j]) > 1e12 || fabs(decode[2 * j + 1]) > 1e12)
            return NULL;
        scale[j] = (decode[2 * j + 1] - decode[2 * j]) / ((UINT64_C(1) << bits) - 1);
    }
    size_t len = (count * channels * bits + 7) / 8;
    Buffer data = {0};
    double *values = NULL;
    if (decode_front(file, fn, &data, len) && data.len >= len) values = take(arena, count * channels, sizeof(double));
    if (values) {
        size_t pos = 0;
        for (size_t i = 0; i < count; ++i)
            for (int j = 0; j < channels; ++j) {
                uint32_t v = 0;
                for (size_t k = 0; k < bits; ++k, ++pos) v = (v << 1) | ((data.data[pos >> 3] >> (7 - (pos & 7))) & 1);
                values[i * channels + j] = decode[2 * j] + v * scale[j];
            }
    }
    discard(&data);
    return values;
}

static bool tint_table(ColorModel *m, Scene *s, Obj fn, int channels)
{
    File *file = s->file;
    TintTable *t = take(&s->arena, 1, sizeof *t);
    if (!t || !file || (channels != 1 && channels != 3 && channels != 4) ||
        !numbers(get(file, fn, "Domain"), t->domain, 2 * m->n) ||
        !numbers(get(file, fn, "Range"), t->range, 2 * channels))
        return false;
    Obj size = get(file, fn, "Size"), encode = get(file, fn, "Encode");
    if (item(size, m->n).kind || (encode.kind && !numbers(encode, t->encode, 2 * m->n))) return false;
    size_t total = 1;
    for (int i = 0; i < m->n; ++i) {
        size_t n;
        if (!natural(item(size, i), (1u << 18) / total, &n) || !n || !(t->domain[2 * i] < t->domain[2 * i + 1]) ||
            fabs(t->domain[2 * i]) > 1e12 || fabs(t->domain[2 * i + 1]) > 1e12)
            return false;
        total *= n;
        t->size[i] = (int)n;
        if (!encode.kind) {
            t->encode[2 * i] = 0;
            t->encode[2 * i + 1] = n - 1;
        } else if (fabs(t->encode[2 * i]) > 1e12 || fabs(t->encode[2 * i + 1]) > 1e12) return false;
    }
    t->channels = channels;
    t->values = mark_samples(file, fn, &s->arena, total, channels, t->range);
    m->table = t;
    return t->values != NULL;
}

static void interpolate_tint(const TintTable *t, const double *v, int n, double *out)
{
    int index[1 << MAX_INKS], count = 1, stride = t->channels, start = 0;
    double weight[1 << MAX_INKS];
    index[0] = 0;
    weight[0] = 1;
    // The first input varies fastest. Only split a weight when the
    // coordinate lies strictly between samples, even on singleton axes.
    for (int j = 0; j < n; ++j) {
        const double *d = t->domain + 2 * j, *e = t->encode + 2 * j;
        double x = clip_value(clip_value(v[j], 0, 1), d[0], d[1]);
        double u = (x - d[0]) / (d[1] - d[0]);
        double p = clip_value(e[0] + u * (e[1] - e[0]), 0, t->size[j] - 1);
        int i = (int)p;
        start += stride * i;
        double f = p - i;
        if (f > 0) {
            for (int k = 0; k < count; ++k) {
                index[k + count] = index[k] + stride;
                weight[k + count] = f * weight[k];
                weight[k] *= 1 - f;
            }
            count *= 2;
        }
        stride *= t->size[j];
    }
    for (int j = 0; j < t->channels; ++j) {
        double value = 0;
        for (int i = 0; i < count; ++i) value += weight[i] * t->values[start + index[i] + j];
        out[j] = clip_value(value, t->range[2 * j], t->range[2 * j + 1]);
    }
}

static ColorModel *common_model(Scene *s, Obj d);

// A device palette or tint ramp assumes the component ranges of a simple
// model. If the base needed the general converter, use it for the whole
// space, just as when the base had not already been used on its own.
static ColorModel *simple_base(Scene *s, Obj d)
{
    ColorModel *m = common_model(s, d);
    return m && m->type != GENERAL ? m : NULL;
}

static bool palette(ColorModel *m, Scene *s, Obj d)
{
    Obj base = resolve(s->file, item(d, 1));
    int n = name(base, "DeviceRGB") ? 3 : name(base, "DeviceGray") ? 1 : 0;
    ColorModel *space = NULL;
    if (name(base, "DeviceCMYK") || (base.kind == ARRAY && !name(resolve(s->file, item(base, 0)), "Indexed"))) {
        space = simple_base(s, base);
        if (!space) return false;
        n = space->n;
    }
    size_t max;
    if (!n || !natural(resolve(s->file, item(d, 2)), 255, &max)) return false;
    Obj table = resolve(s->file, item(d, 3));
    Buffer b = {0};
    size_t length = n * (max + 1);
    m->last = (int)max;
    m->palette = take(&s->arena, max + 1, sizeof(Color));
    if (!m->palette) return false;
    bool ok = table.kind == STRING ? unquote(table, &b, 4096)
                                   : table.kind == DICT && decode_stream(s->file, table, &b, 4096);
    ok = ok && b.len == length;
    for (size_t j = 0; ok && j <= max; ++j) {
        const Byte *p = b.data + n * j;
        if (!space) {
            m->palette[j] = (Color){p[0] / 255., p[n / 2] / 255., p[n - 1] / 255.};
            continue;
        }
        Obj v[MAX_INKS] = {0};
        for (int k = 0; k < n; ++k) {
            double t = p[k] / 255.;
            if (space->type == LAB) {
                if (!k) t *= 100;
                else {
                    const double *r = space->cie.range + 2 * (k - 1);
                    t = r[0] + t * (r[1] - r[0]);
                }
            }
            v[k] = (Obj){.kind = NUMBER, .num = t};
        }
        ok = color_convert(space, v, n, m->palette + j);
    }
    discard(&b);
    return ok;
}

// Paint for all inks at once (crop marks have it) is seen through its tint
// transform like any other. An ink that is named None leaves no mark, but it
// counts as an input where there are others.
static bool colorant(Obj v, bool single) { return v.kind == NAME && !(single && name(v, "None")); }

static bool tint_ramp(ColorModel *m, File *file, Obj fn, int channels)
{
    TintRamp *r = &m->ramp;
    Obj power = get(file, fn, "N"), lo = get(file, fn, "C0"), hi = get(file, fn, "C1");
    Obj range = get(file, fn, "Range");
    *r = (TintRamp){.to = {1}, .range = {0, 1, 0, 1, 0, 1, 0, 1}, .power = power.num, .channels = channels};
    if ((channels != 1 && channels != 3 && channels != 4) || !(r->power > 0 && r->power <= 1024) ||
        !numbers(get(file, fn, "Domain"), r->input, 2) || r->input[0] > r->input[1] ||
        (r->input[0] < 0 && r->power != trunc(r->power)) ||
        ((channels != 1 || lo.kind) && !numbers(lo, r->from, channels)) ||
        ((channels != 1 || hi.kind) && !numbers(hi, r->to, channels)) ||
        (range.kind && !numbers(range, r->range, 2 * channels)))
        return false;
    if (m->alternate && m->alternate->type == LAB && !range.kind) {
        r->range[1] = 100;
        memcpy(r->range + 2, m->alternate->cie.range, 4 * sizeof(double));
    }
    double top = fmax(fabs(r->input[0]), fabs(r->input[1]));
    if (top > 1 && r->power * log2(top) > 980) return false;
    for (int i = 0; i < channels; ++i)
        if (fabs(r->from[i]) > 1e10 || fabs(r->to[i]) > 1e10 || r->range[2 * i] > r->range[2 * i + 1]) return false;
    return true;
}

// Where the colour space that a file defines at this place is found again.
static ColorModel **color_slot(Scene *s, const Byte *key)
{
    enum { SLOTS = 1024 };
    if (!s->color_slots) {
        s->color_slots = take(&s->arena, SLOTS, sizeof *s->color_slots);
        if (!s->color_slots) return NULL;
        memset(s->color_slots, 0, SLOTS * sizeof *s->color_slots);
    }
    return s->color_slots + ((uint64_t)(uintptr_t)key * UINT64_C(0x9e3779b97f4a7c15) >> 54);
}

static ColorModel *keep_model(ColorModel *m, const Byte *key, ColorModel **slot)
{
    m->key = key;
    m->chain = *slot;
    return *slot = m;
}

static bool work_with(Scene *s, ColorModel *m)
{
    ColorWork *w = s->color_work;
    if (!w) {
        w = s->color_work = take(&s->arena, 1, sizeof *w);
        if (!w) return false;
        memset(w, 0, sizeof *w);
    }
    m->work = w;
    const int slots = m->fn ? function_slots(m->fn) : 0;
    if (slots > w->slots) {
        registers_drop(w->bank);
        w->bank = registers_make(slots);
        w->slots = w->bank ? slots : 0;
    }
    return slots <= w->slots;
}

static ColorModel *common_model(Scene *s, Obj d)
{
    if (!d.raw.data || (d.kind != ARRAY && !name(d, "DeviceCMYK"))) return NULL;
    ColorModel **slot = color_slot(s, d.raw.data);
    if (!slot) return NULL;
    for (ColorModel *m = *slot; m; m = m->chain)
        if (m->key == d.raw.data) return m;
    ColorModel *m = take(&s->arena, 1, sizeof *m);
    if (!m) return NULL;
    *m = (ColorModel){.next = s->colors, .n = 1};
    s->colors = m;
    File *file = s->file;
    if (name(d, "DeviceCMYK")) {
        // DeviceCMYK remains here when the current resources leave it as is.
        double range[2 * MAX_PARTS];
        if (file) space_tint(&m->tint, &s->arena, file, d, 1, range);
        m->type = CMYK;
        m->n = 4;
        return keep_model(m, d.raw.data, slot);
    }
    Obj type = resolve(file, item(d, 0));
    if (name(type, "Lab") || name(type, "CalRGB") || name(type, "CalGray") || name(type, "ICCBased")) {
        Obj params = resolve(file, item(d, 1));
        if (params.kind != DICT || item(d, 2).kind) return NULL;
        m->n = name(type, "CalGray") ? 1 : 3;
        if (name(type, "Lab")) {
            m->type = LAB;
            if (!cie_init(&m->cie, file, params)) return NULL;
        } else if (name(type, "ICCBased")) {
            m->type = PROFILE;
            // Lookup tables need the black point of both sides as well.
            double range[2 * MAX_PARTS];
            if (file && get(file, params, "N").num == 4 && space_tint(&m->tint, &s->arena, file, d, 1, range)) m->n = 4;
            else if (!load_profile(m, s, params)) return NULL;
            else if (m->profile) space_tint(&m->tint, &s->arena, file, d, 1, range);
        } else {
            m->type = CAL;
            if (!calibrated(m, file, params)) return NULL;
        }
    } else if (item(d, 4).kind) return NULL;
    else if (name(type, "Indexed")) {
        m->type = INDEXED;
        if (!palette(m, s, d)) return NULL;
    } else {
        Obj names = resolve(file, item(d, 1)), base = resolve(file, item(d, 2));
        Obj fn = resolve(file, item(d, 3));
        m->type = TINT;
        if (name(type, "Separation")) {
            // A Separation tint transform must be a single function.
            if (!colorant(names, true) || fn.kind != DICT) return NULL;
        } else if (name(type, "DeviceN") && names.kind == ARRAY) {
            bool marks = false;
            m->n = 0;
            Lexer it = elements(names);
            for (;;) {
                Obj key = object(&it);
                if (!key.kind) break;
                if (m->n == MAX_INKS || !colorant(key = resolve(file, key), false)) return NULL;
                marks |= !name(key, "None");
                ++m->n;
            }
            if (!m->n || !marks) return NULL;
        } else return NULL;
        int n = name(base, "DeviceRGB") ? 3 : name(base, "DeviceGray") ? 1 : 0;
        if (base.kind == ARRAY || name(base, "DeviceCMYK")) {
            if (base.kind == ARRAY) {
                Obj space = resolve(file, item(base, 0));
                if (!name(space, "CalRGB") && !name(space, "CalGray") && !name(space, "Lab") &&
                    !name(space, "ICCBased"))
                    return NULL;
            }
            m->alternate = simple_base(s, base);
            if (!m->alternate) return NULL;
            n = m->alternate->n;
        }
        m->parts = n;
        Obj kind = get(file, fn, "FunctionType");
        if (kind.kind == NUMBER && kind.num == 0) {
            if (!tint_table(m, s, fn, n)) return NULL;
        } else if (m->n == 1 && kind.num == 2) {
            if (!tint_ramp(m, file, fn, n)) return NULL;
        } else {
            // One function, not an array of them as a shading may have.
            if (!file || fn.kind != DICT || !(m->fn = function_load_n(file, fn, m->n, n)) || !work_with(s, m))
                return NULL;
        }
    }
    return keep_model(m, d.raw.data, slot);
}

// What the forms above leave: tables and calculators of any size, alternates
// of every kind, and profiles that only a colour engine reads.
static ColorModel *general_model(Scene *s, Obj d)
{
    File *file = s->file;
    if (!file || d.kind != ARRAY) return NULL;
    Obj type = resolve(file, item(d, 0)), names = resolve(file, item(d, 1));
    int base = name(type, "Indexed") ? 1 : name(type, "Separation") || name(type, "DeviceN") ? 2 : 0;
    if (name(type, "Separation") && !colorant(names, true)) return NULL;
    if (name(type, "DeviceN")) {
        Lexer it = elements(names);
        bool marks = false;
        for (Obj key; (key = object(&it)).kind;) {
            if (!colorant(key = resolve(file, key), false)) return NULL;
            marks |= !name(key, "None");
        }
        if (!marks) return NULL;
    }
    // Process inks can have another meaning, as in common_model.
    Obj other = d;
    for (int i = 0; base && i < 4; ++i) {
        other = resolve(file, item(other, base));
        if (name(other, "DeviceCMYK") && !common_model(s, other)) return NULL;
        type = resolve(file, item(other, 0));
        base = other.kind != ARRAY                                 ? 0
               : name(type, "Indexed")                             ? 1
               : name(type, "Separation") || name(type, "DeviceN") ? 2
                                                                   : 0;
    }
    ColorModel *m = take(&s->arena, 1, sizeof *m), **slot = color_slot(s, d.raw.data);
    double range[2 * MAX_PARTS];
    if (!m || !slot) return NULL;
    *m = (ColorModel){.type = GENERAL};
    // An index is a whole number below 256, whatever the largest one is.
    if (!space_tint(&m->tint, &s->arena, file, d, 255, range)) return NULL;
    m->n = m->tint.parts;
    if (!work_with(s, m)) return NULL;
    // The first colour has all inks of a tint, and else zeros.
    m->last = name(resolve(file, item(d, 0)), "Separation") || name(resolve(file, item(d, 0)), "DeviceN");
    m->next = s->colors;
    s->colors = m;
    return keep_model(m, d.raw.data, slot);
}

ColorModel *color_model(Scene *s, Obj d)
{
    ColorModel *m = common_model(s, d);
    return m || !d.raw.data ? m : general_model(s, d);
}

// The colour of values, or that of black inks before any is set.
static bool make_color(ColorModel *m, double *v, bool set, Color *out)
{
    if (m->tint.space) {
        float rgb[3];
        for (int j = 0; m->type != GENERAL && j < m->n; ++j) v[j] = clip_value(v[j], 0, 1);
        tint_color(&m->tint, v, rgb);
        *out = (Color){rgb[0], rgb[1], rgb[2]};
        return true;
    }
    switch (m->type) {
    case GENERAL: return false;
    case CMYK: {
        // ISO 32000-1, 10.3.2, uncalibrated subtractive process inks.
        // The device color space starts at black.
        double paper = set ? 1 - clip_value(v[3], 0, 1) : 0;
        *out = (Color){paper - clip_value(v[0], 0, paper), paper - clip_value(v[1], 0, paper),
                       paper - clip_value(v[2], 0, paper)};
        return true;
    }
    case LAB: *out = lab_rgb(&m->cie, v); return true;
    case CAL:
    case PROFILE: *out = m->profile ? profile_rgb(m, v) : calibrated_rgb(m, v); return true;
    case INDEXED: *out = m->palette[(int)(clip_value(v[0], 0, m->last) + .5)]; return true;
    case TINT: {
        double result[4] = {0};
        for (int j = 0; j < m->n; ++j) v[j] = clip_value(v[j], 0, 1);
        if (m->table) interpolate_tint(m->table, v, m->n, result);
        else if (m->fn) {
            const double *in[MAX_INKS];
            for (int j = 0; j < m->n; ++j) in[j] = v + j;
            if (!evaluate_n(m->fn, m->work->bank, in, 1, result, 4)) return false;
        } else {
            const TintRamp *r = &m->ramp;
            double t = pow(clip_value(v[0], r->input[0], r->input[1]), r->power);
            for (int j = 0; j < r->channels; ++j)
                result[j] = clip_value(r->from[j] + t * (r->to[j] - r->from[j]), r->range[2 * j], r->range[2 * j + 1]);
        }
        if (m->parts == 1) result[2] = result[1] = result[0];
        if (m->alternate) {
            Obj alt[4];
            for (int j = 0; j < m->alternate->n; ++j) alt[j] = (Obj){.kind = NUMBER, .num = result[j]};
            return color_convert(m->alternate, alt, m->alternate->n, out);
        }
        *out = (Color){clip_value(result[0], 0, 1), clip_value(result[1], 0, 1), clip_value(result[2], 0, 1)};
        return true;
    }
    }
    return false;
}

static bool made_by(const Made *a, const ColorModel *m, const double *v)
{ return a->by == m && !memcmp(a->v, v, sizeof a->v); }

// Where the colour of these values is, or where it goes.
static Made *made_at(const ColorModel *m, const double *v)
{
    uint64_t key = (uintptr_t)m, bits;
    for (int j = 0; j < MADE_INKS; ++j) {
        memcpy(&bits, v + j, sizeof bits);
        key = (key ^ bits) * UINT64_C(0x9e3779b97f4a7c15);
        key ^= key >> 32;
    }
    Made *set = m->work->made + key % (MADE / MADE_WAYS) * MADE_WAYS;
    for (int j = 0; j < MADE_WAYS; ++j)
        if (!set[j].by || made_by(set + j, m, v)) return set + j;
    return set + (key >> 32) % MADE_WAYS;
}

bool color_convert(ColorModel *m, const Obj *a, int n, Color *out)
{
    if (!m || (a && m->n != n)) return false;
    double v[MAX_PARTS] = {0};
    for (int j = 0; j < m->n; ++j) {
        if (a && a[j].kind != NUMBER) return false;
        v[j] = a ? a[j].num : m->type == TINT || (m->type == GENERAL && m->last) || (m->type == CMYK && j == 3);
    }
    Made *made = m->work && m->n <= MADE_INKS ? made_at(m, v) : NULL, now = {.by = m};
    if (made && made_by(made, m, v)) {
        *out = made->color;
        return true;
    }
    memcpy(now.v, v, sizeof now.v);
    if (!make_color(m, v, a != NULL, out)) return false;
    now.color = *out;
    if (made) *made = now;
    return true;
}

int color_parts(const ColorModel *m) { return m ? m->n : 0; }

// Programs reckon in the registers of the page, and keep what they have made.
bool color_shared(const ColorModel *m)
{
    for (; m; m = m->alternate)
        if (m->work) return false;
    return true;
}

bool color_plain(Scene *s, Obj d, int parts)
{
    if (name(d, parts == 1 ? "DeviceGray" : "DeviceRGB")) return true;
    ColorModel *m = color_model(s, d);
    if (!m || m->n != parts || m->type == INDEXED) return false;
    // The curves are smooth, so a coarse grid shows what they do. The answer
    // is kept because every form can name the space again.
    enum { STEPS = 9 };
    const double near = 3. / 255;
    if (!m->checked) {
        m->checked = 1;
        for (int i = 0; i < (parts == 1 ? STEPS : STEPS * STEPS * STEPS); ++i) {
            double v[3] = {i % STEPS / (STEPS - 1.), i / STEPS % STEPS / (STEPS - 1.),
                           i / STEPS / STEPS / (STEPS - 1.)};
            Obj a[3] = {{.kind = NUMBER, .num = v[0]}, {.kind = NUMBER, .num = v[1]}, {.kind = NUMBER, .num = v[2]}};
            if (parts == 1) v[1] = v[2] = v[0];
            Color c;
            if (!color_convert(m, a, parts, &c)) return false;
            if (!(fabs(c.r - v[0]) < near && fabs(c.g - v[1]) < near && fabs(c.b - v[2]) < near)) return false;
        }
        m->checked = 2;
    }
    return m->checked == 2;
}

static Obj remap_space(File *file, Obj value, const Obj defaults[3], int left)
{
    if (!left) return value;
    const Obj space = resolve(file, value);
    if (space.kind == NAME) {
        const int family = name(space, "DeviceGray") ? 0
                         : name(space, "DeviceRGB")  ? 1
                         : name(space, "DeviceCMYK") ? 2 : -1;
        // Use the replacement as defined, just as for a direct device selection.
        // This also stops a default that refers to a device space from cycling.
        return family >= 0 && defaults[family].kind ? defaults[family] : value;
    }
    if (space.kind != ARRAY) return value;
    const Obj type = resolve(file, item(space, 0));
    int index = 0;
    if (name(type, "Separation") || name(type, "DeviceN")) index = 2;
    else if (name(type, "Indexed") || name(type, "Pattern")) index = 1;
    else if (item(space, 1).kind) return value;
    const Obj base = item(space, index);
    const Obj mapped = remap_space(file, base, defaults, left - 1);
    // Keep untouched definitions and indirect references intact. A changed definition
    // has its own cache identity, even when another form uses the same PDF object.
    if (mapped.raw.data == base.raw.data) return value;
    return mapped.kind == INVALID ? mapped : file_changed(file, space, base.raw, mapped.raw);
}

// ISO 32000-1, 8.6.5.6: the remapping also applies to bases and alternates.
Obj color_remap(File *file, Obj space, const Obj defaults[3])
{
    if (!defaults[0].kind && !defaults[1].kind && !defaults[2].kind) return space;
    // Also bound the walk through ordinary indirect objects and singleton arrays.
    return remap_space(file, space, defaults, 6);
}

void color_drop(Scene *s)
{
    for (ColorModel *m = s->colors; m; m = m->next) function_drop(m->fn);
    if (s->color_work) registers_drop(s->color_work->bank);
}
