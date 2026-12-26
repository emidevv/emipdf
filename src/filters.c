// SPDX-License-Identifier: AGPL-3.0-or-later
#include "filters.h"
#include "lex.h"
#include <string.h>

static bool padding(Bytes src, size_t from)
{
    while (from < src.len)
        if (!white(src.data[from++])) return false;
    return true;
}

static bool hex(Bytes src, Buffer *out, size_t limit)
{
    int lead = -1;
    for (size_t i = 0; i < src.len; ++i) {
        Byte c = src.data[i];
        if (white(c)) continue;
        if (c == '>') {
            Byte last = lead < 0 ? 0 : (Byte)(lead << 4);
            return lead < 0 || append(out, &last, 1, limit);  // what follows is not part of the data
        }
        unsigned lower = c | 32;
        int n = digit(c) ? c - '0' : lower >= 'a' && lower <= 'f' ? (int)lower - 'a' + 10 : -1;
        if (n < 0) return false;
        if (lead < 0) lead = n;
        else {
            Byte value = (Byte)((lead << 4) + n);
            if (!append(out, &value, 1, limit)) return false;
            lead = -1;
        }
    }
    return false;
}

static bool quartet(Buffer *out, size_t limit, uint64_t word, size_t count)
{
    if (word > UINT32_MAX) return false;
    Byte raw[4] = {(Byte)(word >> 24), (Byte)(word >> 16), (Byte)(word >> 8), (Byte)word};
    return append(out, raw, count, limit);
}

static bool ascii85(Bytes src, Buffer *out, size_t limit)
{
    uint64_t word = 0;
    unsigned digits = 0;
    for (size_t i = 0; i < src.len; ++i) {
        Byte c = src.data[i];
        if (white(c)) continue;
        if (c == '~') {
            if (++i == src.len || src.data[i] != '>' || digits == 1) return false;
            if (!digits) return true;
            for (unsigned j = digits; j < 5; ++j) word = word * 85 + 84;
            return quartet(out, limit, word, digits - 1);
        }
        if (c == 'z') {
            if (digits || !quartet(out, limit, 0, 4)) return false;
        } else {
            if (c < '!' || c > 'u') return false;
            word = word * 85 + c - '!';
            if (++digits == 5) {
                if (!quartet(out, limit, word, 4)) return false;
                digits = 0;
                word = 0;
            }
        }
    }
    return false;
}

static bool runs(Bytes src, Buffer *out, size_t limit)
{
    for (size_t i = 0; i < src.len;) {
        unsigned c = src.data[i++];
        if (c == 128) return padding(src, i);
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
    return false;
}

// A dictionary entry points one code backward in the history of the
// dictionary, so a walk to a literal takes fewer than 4096 steps.
// Code 256 resets the dictionary, 257 ends it, 258 is the first string.
static bool lzw(Bytes src, Buffer *out, size_t limit, bool early)
{
    uint16_t parent[4096];
    Byte last[4096], reverse[4096];
    size_t i = 0;
    unsigned next = 258, width = 9, bits = 0, acc = 0, prior = 4096;
    Byte first = 0;
    for (;;) {
        while (bits < width) {
            if (i == src.len) return false;
            acc = (acc << 8) | src.data[i++];
            bits += 8;
        }
        unsigned code = (acc >> (bits - width)) & ((1u << width) - 1);
        bits -= width;
        if (code == 257) return padding(src, i);
        if (code == 256) {
            next = 258;
            width = 9;
            prior = 4096;
            continue;
        }
        if (code > next || (prior == 4096 && code >= 256)) return false;
        unsigned cur = code;
        size_t len = 0;
        // The input can refer to the entry we are about to add. In
        // that case the string is the previous string plus its first byte.
        if (cur == next) {
            reverse[len++] = first;
            cur = prior;
        }
        while (cur >= 256) {
            if (cur < 258 || cur >= next || len >= sizeof reverse - 1) return false;
            reverse[len++] = last[cur];
            cur = parent[cur];
        }
        reverse[len++] = first = (Byte)cur;
        if (len > limit - out->len || !reserve(out, out->len + len, limit)) return false;
        while (len) out->data[out->len++] = reverse[--len];
        if (prior != 4096 && next < 4096) {
            parent[next] = (uint16_t)prior;
            last[next++] = first;
            if (width < 12 && next + early == (1u << width)) ++width;
        }
        prior = code;
    }
}

bool filter_decode(Encoding kind, Bytes data, Buffer *out, size_t limit, bool early_change)
{
    if (out->len) return false;
    switch (kind) {
    case HEX_FILTER: return hex(data, out, limit);
    case A85_FILTER: return ascii85(data, out, limit);
    case RUN_FILTER: return runs(data, out, limit);
    case LZW_FILTER: return lzw(data, out, limit, early_change);
    }
    return false;
}

bool tiff_rows(Buffer *data, size_t columns, size_t colors, unsigned bits)
{
    if (!columns || !colors || colors > 32 || columns > (1u << 28) || !bits || bits > 16 || (bits & (bits - 1)))
        return false;
    size_t samples = columns * colors, stride = (samples * bits + 7) / 8;
    if (data->len % stride) return false;
    for (size_t y = 0; y < data->len; y += stride) {
        Byte *row = data->data + y;
        if (bits == 8) {
            for (size_t i = colors; i < samples; ++i) row[i] += row[i - colors];
        } else if (bits == 16) {
            for (size_t i = 2 * colors; i < stride; i += 2) {
                size_t j = i - 2 * colors;
                unsigned v = (row[i] << 8) + row[i + 1] + (row[j] << 8) + row[j + 1];
                row[i] = (Byte)(v >> 8);
                row[i + 1] = (Byte)v;
            }
        } else {
            // Read the already reconstructed sample of this component.
            unsigned mask = (1u << bits) - 1;
            for (size_t i = colors * bits; i < samples * bits; i += bits) {
                size_t j = i - colors * bits;
                unsigned l = 8 - bits - (i & 7), r = 8 - bits - (j & 7);
                unsigned v = ((row[i / 8] >> l) + (row[j / 8] >> r)) & mask;
                row[i / 8] = (Byte)((row[i / 8] & ~(mask << l)) | (v << l));
            }
        }
    }
    return true;
}
