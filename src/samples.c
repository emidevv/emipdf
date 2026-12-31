// SPDX-License-Identifier: AGPL-3.0-or-later
#include "samples.h"
#include <string.h>

enum { MAX_SAMPLES = 128u << 20 };

static inline double clamp01_s(double x) { return x < 0 ? 0 : x > 1 ? 1 : x; }
static inline double clamp_r(double x, double lo, double hi) { return x < lo ? lo : x > hi ? hi : x; }

static bool flag(File *file, Obj dict, const char *key, int fallback, int *v)
{
    const Obj a = get(file, dict, key);
    *v = missing(a) ? fallback : word(a, "true");
    return missing(a) || *v || word(a, "false");
}

bool fax_open(File *file, Obj params, Fax *fax)
{
    enum { MOST = 1000000 };
    const Obj k = get(file, params, "K");
    size_t cols, rows;
    if ((!missing(k) && (k.kind != NUMBER || !k.integer || fabs(k.num) > MOST)) ||
        !get_natural(file, params, "Columns", 1728, MOST, &cols) || !get_natural(file, params, "Rows", 0, MOST, &rows))
        return false;
    fax->k = missing(k) ? 0 : (int)k.num;
    fax->cols = (int)cols;
    fax->rows = (int)rows;
    return flag(file, params, "EndOfLine", 0, &fax->eol) && flag(file, params, "EncodedByteAlign", 0, &fax->align) &&
           flag(file, params, "EndOfBlock", 1, &fax->end) && flag(file, params, "BlackIs1", 0, &fax->black);
}

bool jpeg_transform(File *file, Obj params, int *transform)
{
    size_t v;
    if (!get_natural(file, params, "ColorTransform", 2, 1, &v)) return false;
    *transform = v > 1 ? -1 : (int)v;
    return true;
}

static bool is_ei_boundary(const Byte *p, const Byte *start, const Byte *end)
{
    if (p <= start || p + 2 > end) return false;
    if (!white(p[-1])) return false;
    if (p[0] != 'E' || p[1] != 'I') return false;
    if (p + 2 == end) return true;
    Byte after = p[2];
    return white(after) || after == '/' || after == '[' || after == '(' || after == '<' || after == '>' ||
           after == ']' || after == '%';
}

// Takes off the filters of data that would end here, but for a codec. Without one there have to be enough samples.
static bool inline_ends(File *file, const Payload *filters, Bytes data, size_t need, Buffer *out)
{
    Payload s = *filters;
    const Packing codec = stream_codec(filters);
    s.data = data;
    out->len = 0;
    // A JPEG picture tells itself where it ends.
    if (codec == BY_DCT && s.count == 1) {
        size_t n = data.len;
        while (n >= 4 && (data.data[n - 2] != 0xFF || data.data[n - 1] != 0xD9)) --n;
        if (n < 4 || data.data[0] != 0xFF || data.data[1] != 0xD8) return false;
    }
    return stream_take(file, &s, codec > BY_RUNS, out, MAX_SAMPLES) && (codec > BY_RUNS || out->len >= need);
}

// The data between ID and EI, which only their filters tell from other bytes. The lexer goes behind EI.
static bool inline_data(File *file, const Payload *filters, Lexer *s, size_t need, Buffer *out)
{
    const Byte *from = s->p;
    const Packing first = filters->filter[0].kind;
    // A Flate stream gives its own end. EI is also a perfectly ordinary
    // pair of bytes in the samples of a stored block.
    if (stream_flate(filters)) {
        const Bytes input = {from, (size_t)(s->end - from)};
        const size_t n = flate_member(input, out, MAX_SAMPLES);
        if (n && n < input.len && white(from[n])) {
            Lexer after = *s;
            after.p = from + n;
            if (out->len >= need && word(token(&after), "EI")) {
                *s = after;
                return true;
            }
        }
        out->len = 0;  // keep the bounded search for writers that only flush
    }
    if (first == BY_ASCII85 || first == BY_HEX) {
        const size_t mark = first == BY_HEX ? 1 : 2;
        const Byte *last = memchr(from, first == BY_HEX ? '>' : '~', (size_t)(s->end - from));
        if (!last || (size_t)(s->end - last) < mark) return false;
        s->p = last + mark;
        const Bytes data = {from, (size_t)(s->p - from)};
        return word(token(s), "EI") && inline_ends(file, filters, data, need, out);
    }
    int tries = 0;
    for (const Byte *p = from; tries < 64 && (p = memchr(p, 'E', (size_t)(s->end - p))); ++p) {
        if (!is_ei_boundary(p, from, s->end)) continue;
        ++tries;
        // The white space in front of it can be a line end of two characters.
        const size_t len = (size_t)(p - from) - 1;
        s->p = p + 2;
        if (inline_ends(file, filters, (Bytes){from, len}, need, out) ||
            (len && p[-1] == '\n' && p[-2] == '\r' && inline_ends(file, filters, (Bytes){from, len - 1}, need, out)))
            return true;
    }
    return false;
}

static inline unsigned unpack_bits(const Byte *row, int idx, int bits)
{
    if (bits == 8) return row[idx];
    if (bits == 16) return ((unsigned)row[2 * idx] << 8) | row[2 * idx + 1];
    int bit = idx * bits;
    return (row[bit >> 3] >> (8 - bits - (bit & 7))) & ((1u << bits) - 1u);
}

static Samples *read_samples(File *file, Arena *arena, Lexer *s, bool *interpolate)
{
    Obj width = {0}, height = {0}, bits = {0}, space = {0}, mask = {0}, decode = {0};
    Obj filter = {0}, parms = {0};
    for (int i = 0;; ++i) {
        Obj k = token(s);
        if (word(k, "ID")) break;
        if (k.kind != NAME || i >= 32) return NULL;
        Obj v = object(s);
        if (v.kind == INVALID || v.kind == END || v.kind == REF) return NULL;
        if (name(k, "Width") || name(k, "W")) width = v;
        else if (name(k, "Height") || name(k, "H")) height = v;
        else if (name(k, "BitsPerComponent") || name(k, "BPC")) bits = v;
        else if (name(k, "ColorSpace") || name(k, "CS")) space = v;
        else if (name(k, "ImageMask") || name(k, "IM")) mask = v;
        else if (name(k, "Decode") || name(k, "D")) decode = v;
        else if (name(k, "Filter") || name(k, "F")) filter = v;
        else if (name(k, "DecodeParms") || name(k, "DP")) parms = v;
        else if (name(k, "Interpolate") || name(k, "I")) {
            *interpolate = word(v, "true");
            if (!*interpolate && !word(v, "false")) return NULL;
        } else if (name(k, "Intent")) {
            if (v.kind != NAME) return NULL;
        } else return NULL;
    }

    // Parse image geometry & color space (Gray, RGB, CMYK, Indexed, or Stencil)
    size_t w, h, depth;
    if (!natural(width, 65536, &w) || !natural(height, 65536, &h) || !w || !h) return NULL;
    bool stencil = word(mask, "true");
    if (mask.kind && !stencil && !word(mask, "false")) return NULL;

    int cs_kind = 0;  // 0=gray, 1=rgb, 2=cmyk, 3=indexed
    int n_comp = 1;
    int idx_base_n = 0;
    size_t idx_hival = 0;
    Obj idx_table = {0};
    if (stencil) {
        if (space.kind || (bits.kind && bits.num != 1)) return NULL;
        depth = 1;
        n_comp = 1;
    } else {
        if (!natural(bits, 16, &depth) || (depth != 1 && depth != 2 && depth != 4 && depth != 8 && depth != 16))
            return NULL;
        Obj sp = space;
        if (sp.kind == ARRAY && !item(sp, 1).kind && item(sp, 0).kind) sp = item(sp, 0);
        if (name(sp, "DeviceGray") || name(sp, "G")) {
            cs_kind = 0;
            n_comp = 1;
        } else if (name(sp, "DeviceRGB") || name(sp, "RGB")) {
            cs_kind = 1;
            n_comp = 3;
        } else if (name(sp, "DeviceCMYK") || name(sp, "CMYK")) {
            cs_kind = 2;
            n_comp = 4;
        } else if (sp.kind == ARRAY && (name(item(sp, 0), "Indexed") || name(item(sp, 0), "I"))) {
            if (depth > 8) return NULL;
            Obj base = item(sp, 1);
            if (base.kind == ARRAY && !item(base, 1).kind) base = item(base, 0);
            if (name(base, "DeviceGray") || name(base, "G")) idx_base_n = 1;
            else if (name(base, "DeviceRGB") || name(base, "RGB")) idx_base_n = 3;
            else if (name(base, "DeviceCMYK") || name(base, "CMYK")) idx_base_n = 4;
            else return NULL;
            if (!natural(item(sp, 2), 255, &idx_hival)) return NULL;
            idx_table = item(sp, 3);
            if (idx_table.kind != STRING || item(sp, 4).kind) return NULL;
            cs_kind = 3;
            n_comp = 1;
        } else return NULL;
    }

    size_t stride = (w * (size_t)n_comp * depth + 7) / 8;
    if (h > MAX_SAMPLES / stride) return NULL;
    size_t expected = stride * h;

    double dec[8];
    for (int c = 0; c < n_comp; ++c) {
        dec[2 * c] = 0;
        dec[2 * c + 1] = (cs_kind == 3) ? (double)((1u << depth) - 1u) : 1.0;
    }
    if (decode.kind && !numbers(decode, dec, n_comp * 2)) return NULL;
    for (int c = 0; c < n_comp * 2; ++c)
        if (fabs(dec[c]) > 1e6) return NULL;
    if (stencil && !((dec[0] == 0 && dec[1] == 1) || (dec[0] == 1 && dec[1] == 0))) return NULL;

    Payload filters;
    if (!payload_open(file, (Bytes){0}, filter, parms, &filters)) return NULL;
    const bool plain = !filters.count;
    const Packing codec = stream_codec(&filters);
    if (codec == BY_JPX || codec == BY_JBIG2 || (codec == BY_FAX && (depth != 1 || n_comp != 1 || cs_kind == 3)) ||
        (codec == BY_DCT && (depth != 8 || stencil || cs_kind == 3)))
        return NULL;

    // Check single whitespace separator after ID
    if (s->p == s->end || !white(*s->p)) return NULL;
    const Byte *after_id = s->p;
    Byte sep = *s->p++;
    if (sep == '\r' && s->p < s->end && *s->p == '\n') ++s->p;
    const Byte *pixels = s->p;

    // Fast path for raw uncompressed Gray/RGB/Stencil (the cases of test/samples.c)
    if (plain && cs_kind <= 1 && depth <= 8) {
        if (expected >= (size_t)(s->end - pixels)) return NULL;
        const Byte *after = pixels + expected;
        if (!white(*after)) {
            // If sep was \r\n and \n was actually the first raw pixel byte, retry from after_id+1
            if (sep == '\r' && pixels == after_id + 2 && expected < (size_t)(s->end - (after_id + 1))) {
                pixels = after_id + 1;
                after = pixels + expected;
            }
            if (!white(*after)) return NULL;
        }
        s->p = after;
        if (!word(token(s), "EI")) return NULL;
        Samples *out = take(arena, 1, sizeof *out);
        Byte *data = take(arena, expected, 1);
        if (!out || !data) return NULL;
        memcpy(data, pixels, expected);
        *out = (Samples){.raw = {data, expected},
                         .stride = stride,
                         .w = (int)w,
                         .h = (int)h,
                         .n = n_comp,
                         .bits = (int)depth,
                         .stencil = stencil};
        memcpy(out->decode, dec, (size_t)(n_comp * 2) * sizeof(double));
        return out;
    }

    Buffer decoded = {0};
    bool ok;
    if (plain) {
        // Raw 16-bit, CMYK, or Indexed
        if (expected >= (size_t)(s->end - pixels)) return NULL;
        s->p = pixels + expected;
        ok = white(*s->p) && word(token(s), "EI") && append(&decoded, pixels, expected, MAX_SAMPLES);
    } else ok = inline_data(file, &filters, s, expected, &decoded);

    if (ok && codec > BY_RUNS) {
        const Obj params = filters.filter[filters.count - 1].params;
        CodecHeader head = {.n = n_comp, .transform = -1};
        memcpy(head.decode, dec, sizeof head.decode);
        if (codec == BY_DCT) ok = jpeg_transform(file, params, &head.transform);
        else
            ok = fax_open(file, params, &head.fax) && (size_t)head.fax.cols == w &&
                 (!head.fax.rows || (size_t)head.fax.rows == h);
        const size_t total = sizeof head + decoded.len;
        Samples *out = ok ? take(arena, 1, sizeof *out) : NULL;
        Byte *data = out ? take(arena, total, 1) : NULL;
        if (data) {
            memcpy(data, &head, sizeof head);
            memcpy(data + sizeof head, decoded.data, decoded.len);
            *out = (Samples){.raw = {data, total},
                             .stride = stride,
                             .w = (int)w,
                             .h = (int)h,
                             .n = codec == BY_DCT ? JPEG_LATER : FAX_LATER,
                             .bits = (int)depth,
                             .stencil = stencil};
        }
        discard(&decoded);
        return data ? out : NULL;
    }
    if (!ok) {
        discard(&decoded);
        return NULL;
    }

    // Indexed inline image: expand palette into 8-bit Gray (n=1), RGB (n=3), or CMYK (n=4)
    if (cs_kind == 3) {
        Buffer pal = {0};
        size_t need = (size_t)idx_base_n * (idx_hival + 1);
        if (!unquote(idx_table, &pal, 4096) || pal.len < need) {
            discard(&pal);
            discard(&decoded);
            return NULL;
        }
        size_t out_stride = w * (size_t)idx_base_n;
        size_t out_size = out_stride * h;
        Samples *out = take(arena, 1, sizeof *out);
        Byte *data = take(arena, out_size, 1);
        if (!out || !data) {
            discard(&pal);
            discard(&decoded);
            return NULL;
        }
        double maxv = (double)((1u << depth) - 1u);
        for (size_t y = 0; y < h; ++y) {
            const Byte *srow = decoded.data + y * stride;
            Byte *drow = data + y * out_stride;
            for (size_t x = 0; x < w; ++x) {
                unsigned v = unpack_bits(srow, (int)x, (int)depth);
                double idx_f = dec[0] + (dec[1] - dec[0]) * ((double)v / maxv);
                int idx = (int)floor(clamp_r(idx_f, 0, (double)idx_hival) + 0.5);
                memcpy(drow + x * (size_t)idx_base_n, pal.data + (size_t)idx * (size_t)idx_base_n, (size_t)idx_base_n);
            }
        }
        discard(&pal);
        discard(&decoded);
        *out = (Samples){.raw = {data, out_size},
                         .stride = out_stride,
                         .w = (int)w,
                         .h = (int)h,
                         .n = idx_base_n,
                         .bits = 8,
                         .stencil = false};
        for (int c = 0; c < (idx_base_n <= 3 ? idx_base_n : 3); ++c) {
            out->decode[2 * c] = 0;
            out->decode[2 * c + 1] = 1;
        }
        return out;
    }

    // CMYK inline image: apply 8-element Decode and store normalized 16-bit big-endian CMYK (n=4, bits=16)
    if (cs_kind == 2) {
        size_t out_stride = w * 8;
        size_t out_size = out_stride * h;
        Samples *out = take(arena, 1, sizeof *out);
        Byte *data = take(arena, out_size, 1);
        if (!out || !data) {
            discard(&decoded);
            return NULL;
        }
        double maxv = (double)((1u << depth) - 1u);
        for (size_t y = 0; y < h; ++y) {
            const Byte *srow = decoded.data + y * stride;
            Byte *drow = data + y * out_stride;
            for (size_t x = 0; x < w; ++x) {
                for (int c = 0; c < 4; ++c) {
                    unsigned s_val = unpack_bits(srow, (int)(4 * x + (size_t)c), (int)depth);
                    double v = clamp01_s(dec[2 * c] + (dec[2 * c + 1] - dec[2 * c]) * ((double)s_val / maxv));
                    unsigned u = (unsigned)(v * 65535.0 + 0.5);
                    drow[8 * x + 2 * c] = (Byte)(u >> 8);
                    drow[8 * x + 2 * c + 1] = (Byte)(u & 0xFFu);
                }
            }
        }
        discard(&decoded);
        *out = (Samples){.raw = {data, out_size},
                         .stride = out_stride,
                         .w = (int)w,
                         .h = (int)h,
                         .n = 4,
                         .bits = 16,
                         .stencil = false};
        return out;
    }

    // Filtered or 16-bit Gray / RGB / Stencil
    Samples *out = take(arena, 1, sizeof *out);
    Byte *data = take(arena, expected, 1);
    if (!out || !data) {
        discard(&decoded);
        return NULL;
    }
    memcpy(data, decoded.data, expected);
    discard(&decoded);
    *out = (Samples){.raw = {data, expected},
                     .stride = stride,
                     .w = (int)w,
                     .h = (int)h,
                     .n = n_comp,
                     .bits = (int)depth,
                     .stencil = stencil};
    memcpy(out->decode, dec, (size_t)(n_comp * 2) * sizeof(double));
    return out;
}

Samples *inline_samples(File *file, Arena *arena, Lexer *s)
{
    bool interpolate = false;
    Samples *out = read_samples(file, arena, s, &interpolate);
    if (out) out->interpolate = interpolate;
    return out;
}
