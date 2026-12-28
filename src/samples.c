// SPDX-License-Identifier: AGPL-3.0-or-later
#include "samples.h"
#include "filters.h"
#include "flate.h"
#include <string.h>

enum { MAX_SAMPLES = 128u << 20, MAX_INLINE_FILTERS = 8 };

static inline double clamp01_s(double x) { return x < 0 ? 0 : x > 1 ? 1 : x; }
static inline double clamp_r(double x, double lo, double hi) { return x < lo ? lo : x > hi ? hi : x; }

// Must match InlineCodecHeader in codec.c when s->n < 0 (deferred CCF/DCT inline image)
typedef struct {
    int n_comp;
    int transform;
    int k, eol, align, cols, rows, end, black;
    double decode[8];
} InlineCodecHeader;

static bool inline_param(Obj dict, const char *key, size_t def, size_t max, size_t *v)
{
    Obj a = dict.kind == DICT ? field(dict, key) : (Obj){0};
    if (!a.kind || word(a, "null")) {
        *v = def;
        return true;
    }
    return natural(a, max, v);
}

static bool inline_bool(Obj v, int fallback, int *out)
{
    if (!v.kind || word(v, "null")) *out = fallback;
    else if (word(v, "false")) *out = 0;
    else if (word(v, "true")) *out = 1;
    else return false;
    return true;
}

static bool inline_predictor(Obj parms, Buffer *out)
{
    if (!parms.kind || word(parms, "null")) return true;
    if (parms.kind != DICT) return false;
    size_t pred, colors, cols, bpc;
    if (!inline_param(parms, "Predictor", 1, 15, &pred)) return false;
    if (pred == 1) return true;
    if ((pred != 2 && pred < 10) || !inline_param(parms, "Colors", 1, 32, &colors) || !colors ||
        !inline_param(parms, "Columns", 1, 1u << 26, &cols) || !cols ||
        !inline_param(parms, "BitsPerComponent", 8, 16, &bpc))
        return false;
    if (bpc != 1 && bpc != 2 && bpc != 4 && bpc != 8 && bpc != 16) return false;
    if (cols > (MAX_SAMPLES * 8) / (colors * bpc)) return false;
    size_t row = (cols * colors * bpc + 7) / 8;
    if (!row) return false;
    if (pred == 2) {
        if (out->len % row != 0) return false;
        size_t rows = out->len / row;
        if (bpc == 8) {
            for (size_t r = 0; r < rows; ++r) {
                Byte *p = out->data + r * row;
                for (size_t j = colors; j < row; ++j) p[j] = (Byte)(p[j] + p[j - colors]);
            }
        } else if (bpc == 16) {
            for (size_t r = 0; r < rows; ++r) {
                Byte *p = out->data + r * row;
                for (size_t x = 1; x < cols; ++x) {
                    for (size_t c = 0; c < colors; ++c) {
                        size_t cur = (x * colors + c) * 2;
                        size_t prv = ((x - 1) * colors + c) * 2;
                        unsigned a = ((unsigned)p[prv] << 8) | p[prv + 1];
                        unsigned b = ((unsigned)p[cur] << 8) | p[cur + 1];
                        unsigned sum = (a + b) & 0xFFFFu;
                        p[cur] = (Byte)(sum >> 8);
                        p[cur + 1] = (Byte)(sum & 0xFFu);
                    }
                }
            }
        } else {
            unsigned mask = (1u << bpc) - 1u;
            for (size_t r = 0; r < rows; ++r) {
                Byte *p = out->data + r * row;
                unsigned prev[32] = {0};
                for (size_t x = 0; x < cols; ++x) {
                    for (size_t c = 0; c < colors; ++c) {
                        size_t bit = (x * colors + c) * bpc;
                        size_t idx = bit >> 3;
                        unsigned shift = (unsigned)(8 - bpc - (bit & 7));
                        unsigned raw = (p[idx] >> shift) & mask;
                        unsigned val = (raw + prev[c]) & mask;
                        p[idx] = (Byte)((p[idx] & ~(mask << shift)) | (val << shift));
                        prev[c] = val;
                    }
                }
            }
        }
        return true;
    }
    size_t step = row + 1;
    if (out->len % step != 0) return false;
    int bpp = (int)((colors * bpc + 7) / 8);
    if (bpp < 1) bpp = 1;
    size_t dst = 0;
    for (size_t i = 0; i < out->len; i += step) {
        int kind = out->data[i];
        memmove(out->data + dst, out->data + i + 1, row);
        if (!predict_row(out->data + dst, dst ? out->data + dst - row : NULL, row, bpp, kind)) return false;
        dst += row;
    }
    out->len = dst;
    return true;
}

static bool inline_rle(Bytes src, Buffer *out, size_t limit)
{
    if (filter_decode(RUN_FILTER, src, out, limit, false, NULL)) return true;
    out->len = 0;
    for (size_t i = 0; i < src.len;) {
        unsigned c = src.data[i++];
        if (c == 128) return true;
        if (c < 128) {
            size_t count = c + 1;
            if (count > src.len - i || !append(out, src.data + i, count, limit)) return false;
            i += count;
        } else {
            size_t count = 257 - c;
            if (i == src.len || count > limit - out->len || !reserve(out, out->len + count, limit)) return false;
            memset(out->data + out->len, src.data[i++], count);
            out->len += count;
        }
    }
    return true;
}

static bool inline_run_lossless(const Obj *flist, const Obj *plist, int count, Bytes raw, Buffer *out, size_t limit)
{
    if (count == 0) return append(out, raw.data, raw.len, limit);
    Buffer cur = {0};
    Bytes in = raw;
    bool ok = true;
    for (int i = 0; ok && i < count; ++i) {
        Obj fl = flist[i], dp = plist[i];
        bool last = (i == count - 1);
        Buffer next = {0};
        Buffer *dst = last ? out : &next;
        if (name(fl, "FlateDecode") || name(fl, "Fl")) {
            ok = flate(in, dst, limit, NULL) && inline_predictor(dp, dst);
        } else if (name(fl, "LZWDecode") || name(fl, "LZW")) {
            size_t early;
            ok = inline_param(dp, "EarlyChange", 1, 1, &early) &&
                 filter_decode(LZW_FILTER, in, dst, limit, early != 0, NULL) && inline_predictor(dp, dst);
        } else if (name(fl, "ASCIIHexDecode") || name(fl, "AHx")) {
            ok = !dp.kind && filter_decode(HEX_FILTER, in, dst, limit, false, NULL);
        } else if (name(fl, "ASCII85Decode") || name(fl, "A85")) {
            ok = !dp.kind && filter_decode(A85_FILTER, in, dst, limit, false, NULL);
        } else if (name(fl, "RunLengthDecode") || name(fl, "RL")) {
            ok = !dp.kind && inline_rle(in, dst, limit);
        } else {
            ok = false;
        }
        discard(&cur);
        if (!last) {
            cur = next;
            in = bytes(&cur);
        }
    }
    discard(&cur);
    return ok;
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

static inline unsigned unpack_bits(const Byte *row, int idx, int bits)
{
    if (bits == 8) return row[idx];
    if (bits == 16) return ((unsigned)row[2 * idx] << 8) | row[2 * idx + 1];
    int bit = idx * bits;
    return (row[bit >> 3] >> (8 - bits - (bit & 7))) & ((1u << bits) - 1u);
}

Samples *inline_samples(Arena *arena, Lexer *s)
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
            if (!word(v, "false") && !word(v, "true")) return NULL;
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

    // Parse filter chain
    if (word(parms, "null")) parms = (Obj){0};
    Obj flist[MAX_INLINE_FILTERS], plist[MAX_INLINE_FILTERS];
    int nf = 0;
    if (!filter.kind || word(filter, "null")) {
        if (parms.kind) return NULL;
    } else if (filter.kind == NAME) {
        flist[0] = filter;
        plist[0] = (parms.kind == ARRAY && !item(parms, 1).kind) ? item(parms, 0) : parms;
        if (word(plist[0], "null")) plist[0] = (Obj){0};
        nf = 1;
    } else if (filter.kind == ARRAY) {
        Lexer fn = elements(filter);
        Lexer pa = parms.kind == ARRAY ? elements(parms) : (Lexer){0};
        for (;;) {
            Obj f1 = object(&fn);
            if (!f1.kind) break;
            if (f1.kind != NAME || nf >= MAX_INLINE_FILTERS) return NULL;
            Obj p1 = {0};
            if (parms.kind == ARRAY) {
                p1 = object(&pa);
                if (!p1.kind) return NULL;
            } else if (parms.kind == DICT) {
                p1 = parms;
            } else if (parms.kind) return NULL;
            if (word(p1, "null")) p1 = (Obj){0};
            flist[nf] = f1;
            plist[nf] = p1;
            ++nf;
        }
        if (parms.kind == ARRAY && token(&pa).kind) return NULL;
        if (parms.kind == DICT && nf > 1) return NULL;
    } else return NULL;

    // Check single whitespace separator after ID
    if (s->p == s->end || !white(*s->p)) return NULL;
    const Byte *after_id = s->p;
    Byte sep = *s->p++;
    if (sep == '\r' && s->p < s->end && *s->p == '\n') ++s->p;
    const Byte *pixels = s->p;

    // Fast path for raw uncompressed Gray/RGB/Stencil (the cases of test/samples.c)
    if (nf == 0 && cs_kind <= 1 && depth <= 8) {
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

    // Check if terminal filter is CCITTFaxDecode or DCTDecode (deferred to codec.c)
    int deferred = 0;  // -1 = CCF, -2 = DCT
    int lossless_n = nf;
    if (nf > 0) {
        Obj last_f = flist[nf - 1];
        if (name(last_f, "CCITTFaxDecode") || name(last_f, "CCF")) {
            if (depth != 1 || n_comp != 1 || cs_kind == 3) return NULL;
            deferred = -1;
            lossless_n = nf - 1;
        } else if (name(last_f, "DCTDecode") || name(last_f, "DCT")) {
            if (depth != 8 || stencil || cs_kind == 3) return NULL;
            deferred = -2;
            lossless_n = nf - 1;
        }
    }

    // Locate EI and decode stream bytes
    Buffer decoded = {0};
    const Byte *ei_end = NULL;
    if (nf == 0) {
        // Raw 16-bit, CMYK, or Indexed
        if (expected >= (size_t)(s->end - pixels)) return NULL;
        const Byte *after = pixels + expected;
        if (!white(*after)) return NULL;
        Lexer chk = {after, s->end};
        if (!word(token(&chk), "EI")) return NULL;
        if (!append(&decoded, pixels, expected, MAX_SAMPLES)) return NULL;
        ei_end = chk.p;
    } else if (name(flist[0], "ASCII85Decode") || name(flist[0], "A85")) {
        // Scan for ~>
        const Byte *p = pixels;
        while (p + 1 < s->end && !(p[0] == '~' && p[1] == '>')) ++p;
        if (p + 1 >= s->end) return NULL;
        const Byte *end_data = p + 2;
        Lexer chk = {end_data, s->end};
        if (!word(token(&chk), "EI")) return NULL;
        if (!inline_run_lossless(flist, plist, lossless_n, (Bytes){pixels, (size_t)(end_data - pixels)}, &decoded,
                                 MAX_SAMPLES)) {
            discard(&decoded);
            return NULL;
        }
        if (!deferred && decoded.len < expected) {
            discard(&decoded);
            return NULL;
        }
        ei_end = chk.p;
    } else if (name(flist[0], "ASCIIHexDecode") || name(flist[0], "AHx")) {
        const Byte *p = memchr(pixels, '>', (size_t)(s->end - pixels));
        if (!p) return NULL;
        const Byte *end_data = p + 1;
        Lexer chk = {end_data, s->end};
        if (!word(token(&chk), "EI")) return NULL;
        if (!inline_run_lossless(flist, plist, lossless_n, (Bytes){pixels, (size_t)(end_data - pixels)}, &decoded,
                                 MAX_SAMPLES)) {
            discard(&decoded);
            return NULL;
        }
        if (!deferred && decoded.len < expected) {
            discard(&decoded);
            return NULL;
        }
        ei_end = chk.p;
    } else {
        // Binary filter(s): scan forward for candidate whitespace + EI boundaries
        int tries = 0;
        for (const Byte *p = pixels + 1; p + 2 <= s->end && tries < 64; ++p) {
            if (p[0] != 'E' || p[1] != 'I' || !is_ei_boundary(p, pixels, s->end)) continue;
            ++tries;
            // Data ends before the whitespace preceding EI (try 1 byte before EI, then 2 if \r\n)
            size_t len1 = (size_t)(p - pixels) - 1;
            size_t lens[2] = {len1, len1};
            int ntry = 1;
            if (len1 >= 1 && p[-1] == '\n' && p[-2] == '\r') {
                lens[1] = len1 - 1;
                ntry = 2;
            }
            for (int t = 0; t < ntry; ++t) {
                decoded.len = 0;
                if (deferred == -2 && lossless_n == 0) {
                    // For raw DCT, require SOI (FF D8) and EOI (FF D9) inside candidate
                    Bytes cand = {pixels, lens[t]};
                    if (cand.len < 4 || cand.data[0] != 0xFF || cand.data[1] != 0xD8) continue;
                    bool has_eoi = false;
                    for (size_t k = cand.len; k >= 2; --k)
                        if (cand.data[k - 2] == 0xFF && cand.data[k - 1] == 0xD9) {
                            has_eoi = true;
                            break;
                        }
                    if (!has_eoi) continue;
                    if (!append(&decoded, cand.data, cand.len, MAX_SAMPLES)) {
                        discard(&decoded);
                        return NULL;
                    }
                    ei_end = p + 2;
                    break;
                }
                if (deferred && lossless_n == 0) {
                    // Raw CCITT: take first clean EI boundary
                    if (!append(&decoded, pixels, lens[t], MAX_SAMPLES)) {
                        discard(&decoded);
                        return NULL;
                    }
                    ei_end = p + 2;
                    break;
                }
                if (inline_run_lossless(flist, plist, lossless_n, (Bytes){pixels, lens[t]}, &decoded, MAX_SAMPLES) &&
                    (deferred || decoded.len >= expected)) {
                    ei_end = p + 2;
                    break;
                }
            }
            if (ei_end) break;
        }
        if (!ei_end) {
            discard(&decoded);
            return NULL;
        }
    }

    s->p = ei_end;

    // Deferred CCITT or DCT: pack InlineCodecHeader + raw codec payload into arena
    if (deferred) {
        Obj dp = plist[nf - 1];
        InlineCodecHeader hdr = {0};
        hdr.n_comp = n_comp;
        hdr.transform = -1;
        hdr.cols = (int)w;
        memcpy(hdr.decode, dec, sizeof hdr.decode);
        if (deferred == -2) {
            if (dp.kind == DICT) {
                Obj ct = field(dp, "ColorTransform");
                if (ct.kind && !word(ct, "null")) {
                    if (ct.kind != NUMBER || !(ct.num == 0 || ct.num == 1)) {
                        discard(&decoded);
                        return NULL;
                    }
                    hdr.transform = (int)ct.num;
                }
            }
        } else {
            Obj k = dp.kind == DICT ? field(dp, "K") : (Obj){0};
            Obj cols = dp.kind == DICT ? field(dp, "Columns") : (Obj){0};
            Obj rows = dp.kind == DICT ? field(dp, "Rows") : (Obj){0};
            Obj dmg = dp.kind == DICT ? field(dp, "DamagedRowsBeforeError") : (Obj){0};
            if ((cols.kind && !word(cols, "null") ? cols.num != w : w != 1728) ||
                (rows.kind && !word(rows, "null") && (rows.kind != NUMBER || (rows.num && rows.num != h))) ||
                (k.kind && !word(k, "null") && (k.kind != NUMBER || !k.integer || fabs(k.num) > 1000000)) ||
                (dmg.kind && dmg.num) ||
                !inline_bool(dp.kind == DICT ? field(dp, "EndOfLine") : (Obj){0}, 0, &hdr.eol) ||
                !inline_bool(dp.kind == DICT ? field(dp, "EncodedByteAlign") : (Obj){0}, 0, &hdr.align) ||
                !inline_bool(dp.kind == DICT ? field(dp, "EndOfBlock") : (Obj){0}, 1, &hdr.end) ||
                !inline_bool(dp.kind == DICT ? field(dp, "BlackIs1") : (Obj){0}, 0, &hdr.black)) {
                discard(&decoded);
                return NULL;
            }
            hdr.k = k.kind == NUMBER ? (int)k.num : 0;
            hdr.rows = rows.kind == NUMBER ? (int)rows.num : 0;
        }
        size_t total = sizeof hdr + decoded.len;
        Samples *out = take(arena, 1, sizeof *out);
        Byte *blob = take(arena, total, 1);
        if (!out || !blob) {
            discard(&decoded);
            return NULL;
        }
        memcpy(blob, &hdr, sizeof hdr);
        memcpy(blob + sizeof hdr, decoded.data, decoded.len);
        discard(&decoded);
        *out = (Samples){.raw = {blob, total},
                         .stride = stride,
                         .w = (int)w,
                         .h = (int)h,
                         .n = deferred,
                         .bits = (int)depth,
                         .stencil = stencil};
        return out;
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
