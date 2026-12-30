// SPDX-License-Identifier: AGPL-3.0-or-later
#include "program.h"
#include <string.h>

// A collection starts with the places of its fonts.
static size_t sfnt_start(Bytes file, int which)
{ return full(file, 0) == 0x74746366 ? full(file, 12 + 4 * (size_t)which) : 0; }

// Where the list of tables names this one, or zero.
static size_t sfnt_entry(Bytes file, int which, const char *tag)
{
    size_t start = sfnt_start(file, which);
    unsigned n = half(file, start + 4);
    for (unsigned i = 0; i < n && start + 28 + 16 * (size_t)i <= file.len; ++i) {
        size_t at = start + 12 + 16 * (size_t)i;
        if (!memcmp(file.data + at, tag, 4)) return at;
    }
    return 0;
}

static Bytes table_of(Bytes file, int which, const char *tag)
{
    size_t at = sfnt_entry(file, which, tag);
    return at ? piece(file, full(file, at + 8), full(file, at + 12)) : (Bytes){0};
}
Bytes sfnt_subtable(Bytes file, int which, const char *tag) { return table_of(file, which, tag); }
Bytes sfnt_table(Bytes file, const char *tag) { return table_of(file, 0, tag); }

bool sfnt_alike(Bytes file, int which)
{
    static const char *const shared[] = {"CFF ", "hhea", "hmtx"};
    for (size_t i = 0; i < sizeof shared / sizeof *shared; ++i) {
        Bytes one = sfnt_table(file, shared[i]), other = table_of(file, which, shared[i]);
        if (!one.len || one.data != other.data || one.len != other.len) return false;
    }
    return true;
}

// Where a map of format 4, 8, 12 or 13 keeps its segments. Each says where it
// ends at "last" and, "apart" bytes on, where it starts.
typedef struct {
    size_t n, last, apart, step;
} Segments;

static Segments segments(Bytes t)
{
    const unsigned format = half(t, 0);
    if (format == 4) {
        const size_t n = half(t, 6) / 2;
        return (Segments){16 + 6 * n > t.len ? 0 : n, 14, 2 + 2 * n, 2};
    }
    if (format != 8 && format != 12 && format != 13) return (Segments){0};
    // Format 8 has a bit before them for each half of a character.
    const size_t from = format == 8 ? 8208 : 16, n = full(t, from - 4), most = t.len < from ? 0 : (t.len - from) / 12;
    return (Segments){n < most ? n : most, from + 4, (size_t)-4, 12};
}

static uint32_t ends(Bytes t, const Segments *s, size_t i)
{
    const size_t at = s->last + s->step * i;
    return s->step == 2 ? half(t, at) : full(t, at);
}

static uint32_t starts(Bytes t, const Segments *s, size_t i)
{
    const size_t at = s->last + s->step * i + s->apart;
    return s->step == 2 ? half(t, at) : full(t, at);
}

static bool rising(Bytes t)
{
    const Segments s = segments(t);
    for (size_t i = 0; i < s.n; ++i)
        if (starts(t, &s, i) > ends(t, &s, i) || (i && starts(t, &s, i) <= ends(t, &s, i - 1))) return false;
    return true;
}

// The segment that has c, or n. A quick look is enough where they rise. In a
// damaged map look at them all, but at no more than one for each glyph.
static size_t segment(const Chart *m, const Segments *s, uint32_t c)
{
    const Bytes t = m->text;
    size_t low = 0, high = s->n;
    while (low < high) {
        size_t middle = low + (high - low) / 2;
        if (ends(t, s, middle) < c) low = middle + 1;
        else high = middle;
    }
    if (low < s->n && c >= starts(t, s, low)) return low;
    if (!m->rising)
        for (low = 0; low < s->n && low < 65536; ++low)
            if (c <= ends(t, s, low) && c >= starts(t, s, low)) return low;
    return s->n;
}

int chart(const Chart *m, uint32_t c)
{
    const Bytes t = m->text;
    if (!t.len) return -1;
    unsigned gid = 0;
    switch (half(t, 0)) {
    case 0: gid = c < 256 ? byte_at(t, 6 + c) : 0; break;
    case 2: {
        // For the first byte of a pair a key says where the second ones are listed, for other bytes it is zero.
        const unsigned high = c >> 8, low = c & 255;
        const unsigned key = c < 65536 ? half(t, 6 + 2 * (size_t)(high ? high : low)) & ~7u : 0;
        const size_t at = 518 + (size_t)key, offset = half(t, at + 6);
        if (c > 65535 || !high != !key || !offset || low < half(t, at) || low - half(t, at) >= half(t, at + 2)) break;
        gid = half(t, at + 6 + offset + 2 * (size_t)(low - half(t, at)));
        if (gid) gid = (gid + half(t, at + 4)) & 65535;
        break;
    }
    case 4: {
        const Segments s = segments(t);
        const size_t i = c > 65535 ? s.n : segment(m, &s, c), from = 16 + 2 * s.n + 2 * i, jump = from + 4 * s.n;
        if (i == s.n) return -1;
        unsigned lo = half(t, from), offset = half(t, jump);
        if (offset == 65535) return -1;
        gid = offset ? half(t, jump + offset + 2 * (c - lo)) : c;
        return offset && !gid ? -1 : (int)((gid + half(t, from + 2 * s.n)) & 65535);
    }
    case 6:
        gid = c >= half(t, 6) && c - half(t, 6) < half(t, 8) ? half(t, 10 + 2 * (size_t)(c - half(t, 6))) : 0;
        break;
    case 10:
        gid = c >= full(t, 12) && c - full(t, 12) < full(t, 16) ? half(t, 20 + 2 * (size_t)(c - full(t, 12))) : 0;
        break;
    case 8:
    case 12:
    case 13: {
        const Segments s = segments(t);
        const size_t i = segment(m, &s, c), at = s.last + 12 * i;
        if (i == s.n) return -1;
        return (int)((full(t, at + 4) + (half(t, 0) == 13 ? 0 : c - full(t, at - 4))) & 65535);
    }
    }
    return gid ? (int)gid : -1;
}

Charts charts(Bytes file, int which)
{
    Charts m = {0};
    Bytes t = table_of(file, which, "cmap");
    int best = 0, looks = 0;
    for (size_t i = 0, n = half(t, 2); i < n && 12 + 8 * i <= t.len; ++i) {
        unsigned owner = half(t, 4 + 8 * i), kind = half(t, 6 + 8 * i);
        Bytes map = piece(t, full(t, 8 + 8 * i), SIZE_MAX);
        unsigned format = half(map, 0);
        if ((format > 12 || format % 2) && format != 13) continue;
        // Nobody believes one of these if anything is wrong with its groups. More than a few are not looked through.
        if ((format == 8 || format > 10) && (++looks > 16 || !rising(map))) continue;
        m.any = true;
        const int rank = owner == 3 && kind == 10 ? 5
                         : !owner && (kind == 4 || kind == 6) && format >= 10 ? 4
                         : owner == 3 && kind == 1 ? 3
                         : !owner && kind == 3 ? 2
                         : !owner ? 1 : 0;
        if (rank > best) {
            best = rank;
            m.unicode.text = map;
        }
        if (owner == 3 && kind == 0) m.symbol.text = map;
        if (owner == 1 && kind == 0) m.roman.text = map;
    }
    m.unicode.rising = rising(m.unicode.text);
    m.symbol.rising = rising(m.symbol.text);
    m.roman.rising = rising(m.roman.text);
    return m;
}

static bool index_at(Bytes c, size_t at, Index *x)
{
    *x = (Index){.count = half(c, at), .size = byte_at(c, at + 2), .offsets = at + 3, .end = at + 2};
    if (at + 2 > c.len) return false;
    if (!x->count) return true;
    if (x->size < 1 || x->size > 4 || x->offsets + (x->count + 1) * x->size > c.len) return false;
    x->data = x->offsets + (x->count + 1) * x->size - 1;
    x->end = x->data + (full(c, x->offsets + x->count * x->size) >> (32 - 8 * x->size));
    return x->end <= c.len;
}

bool cff_font(Bytes c, Cff *font)
{
    Index names, tops, glyphs;
    if (byte_at(c, 0) != 1 || !index_at(c, byte_at(c, 2), &names) || !index_at(c, names.end, &tops) || !tops.count)
        return false;
    size_t from = full(c, tops.offsets) >> (32 - 8 * tops.size),
           to = full(c, tops.offsets + tops.size) >> (32 - 8 * tops.size);
    if (from < 1 || to < from) return false;
    Bytes d = piece(c, tops.data + from, to - from);
    int64_t v = 0;
    size_t outlines = 0;
    *font = (Cff){0};
    for (size_t i = 0; i < d.len;) {
        unsigned b = d.data[i++];
        if (b >= 32 && b <= 246) v = (int64_t)b - 139;
        else if (b >= 247 && b <= 250) v = (int64_t)(b - 247) * 256 + byte_at(d, i++) + 108;
        else if (b >= 251 && b <= 254) v = -(int64_t)(b - 251) * 256 - byte_at(d, i++) - 108;
        else if (b == 28) {
            v = (int16_t)half(d, i);
            i += 2;
        } else if (b == 29) {
            v = (int32_t)full(d, i);
            i += 4;
        } else if (b == 30) {
            do b = byte_at(d, i++);
            while (i < d.len && b >> 4 != 15 && (b & 15) != 15);
            v = 0;
        } else {
            unsigned op = b == 12 ? 256 + byte_at(d, i++) : b;
            size_t at = v > 0 ? (size_t)v : 0;
            if (op == 15) font->names = at;
            if (op == 16) font->codes = at;
            if (op == 17) outlines = at;
            if (op == 256 + 30) font->keyed = true;
            v = 0;
        }
    }
    if (!outlines || !index_at(c, outlines, &glyphs)) return false;
    font->glyphs = glyphs.count;
    return true;
}

// The string or character number of each glyph after the first. The numbers
// 0 to 2 are not positions but character sets of Adobe, which count upwards
// in the first of them only.
bool cff_names(Bytes c, const Cff *font, bool (*see)(void *, unsigned id, unsigned gid), void *arg)
{
    size_t at = font->names, n = font->glyphs;
    if (n > 65536 || at == 1 || at == 2) return false;
    if (!at) {
        for (unsigned g = 1; g < n; ++g)
            if (!see(arg, g, g)) return true;
        return true;
    }
    unsigned format = byte_at(c, at++);
    if (format > 2) return false;
    for (size_t g = 1; g < n;) {
        if (at >= c.len) return false;
        unsigned id = half(c, at), left = format == 0 ? 0 : format == 1 ? byte_at(c, at + 2) : half(c, at + 2);
        at += 2 + format;
        for (unsigned i = 0; i <= left && g < n; ++i, ++g)
            if (!see(arg, (id + i) & 65535, (unsigned)g)) return true;
    }
    return true;
}

static bool keep_glyph(void *arg, unsigned id, unsigned gid)
{
    uint16_t *map = arg;
    if (!map[id]) map[id] = (uint16_t)gid;
    return true;
}

// Appendix A of the note: strings that every compact font has.
enum { STANDARD = 391 };
static const char standard[STANDARD][20] = {
    ".notdef",
    "space",
    "exclam",
    "quotedbl",
    "numbersign",
    "dollar",
    "percent",
    "ampersand",
    "quoteright",
    "parenleft",
    "parenright",
    "asterisk",
    "plus",
    "comma",
    "hyphen",
    "period",
    "slash",
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "colon",
    "semicolon",
    "less",
    "equal",
    "greater",
    "question",
    "at",
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "J",
    "K",
    "L",
    "M",
    "N",
    "O",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "U",
    "V",
    "W",
    "X",
    "Y",
    "Z",
    "bracketleft",
    "backslash",
    "bracketright",
    "asciicircum",
    "underscore",
    "quoteleft",
    "a",
    "b",
    "c",
    "d",
    "e",
    "f",
    "g",
    "h",
    "i",
    "j",
    "k",
    "l",
    "m",
    "n",
    "o",
    "p",
    "q",
    "r",
    "s",
    "t",
    "u",
    "v",
    "w",
    "x",
    "y",
    "z",
    "braceleft",
    "bar",
    "braceright",
    "asciitilde",
    "exclamdown",
    "cent",
    "sterling",
    "fraction",
    "yen",
    "florin",
    "section",
    "currency",
    "quotesingle",
    "quotedblleft",
    "guillemotleft",
    "guilsinglleft",
    "guilsinglright",
    "fi",
    "fl",
    "endash",
    "dagger",
    "daggerdbl",
    "periodcentered",
    "paragraph",
    "bullet",
    "quotesinglbase",
    "quotedblbase",
    "quotedblright",
    "guillemotright",
    "ellipsis",
    "perthousand",
    "questiondown",
    "grave",
    "acute",
    "circumflex",
    "tilde",
    "macron",
    "breve",
    "dotaccent",
    "dieresis",
    "ring",
    "cedilla",
    "hungarumlaut",
    "ogonek",
    "caron",
    "emdash",
    "AE",
    "ordfeminine",
    "Lslash",
    "Oslash",
    "OE",
    "ordmasculine",
    "ae",
    "dotlessi",
    "lslash",
    "oslash",
    "oe",
    "germandbls",
    "onesuperior",
    "logicalnot",
    "mu",
    "trademark",
    "Eth",
    "onehalf",
    "plusminus",
    "Thorn",
    "onequarter",
    "divide",
    "brokenbar",
    "degree",
    "thorn",
    "threequarters",
    "twosuperior",
    "registered",
    "minus",
    "eth",
    "multiply",
    "threesuperior",
    "copyright",
    "Aacute",
    "Acircumflex",
    "Adieresis",
    "Agrave",
    "Aring",
    "Atilde",
    "Ccedilla",
    "Eacute",
    "Ecircumflex",
    "Edieresis",
    "Egrave",
    "Iacute",
    "Icircumflex",
    "Idieresis",
    "Igrave",
    "Ntilde",
    "Oacute",
    "Ocircumflex",
    "Odieresis",
    "Ograve",
    "Otilde",
    "Scaron",
    "Uacute",
    "Ucircumflex",
    "Udieresis",
    "Ugrave",
    "Yacute",
    "Ydieresis",
    "Zcaron",
    "aacute",
    "acircumflex",
    "adieresis",
    "agrave",
    "aring",
    "atilde",
    "ccedilla",
    "eacute",
    "ecircumflex",
    "edieresis",
    "egrave",
    "iacute",
    "icircumflex",
    "idieresis",
    "igrave",
    "ntilde",
    "oacute",
    "ocircumflex",
    "odieresis",
    "ograve",
    "otilde",
    "scaron",
    "uacute",
    "ucircumflex",
    "udieresis",
    "ugrave",
    "yacute",
    "ydieresis",
    "zcaron",
    "exclamsmall",
    "Hungarumlautsmall",
    "dollaroldstyle",
    "dollarsuperior",
    "ampersandsmall",
    "Acutesmall",
    "parenleftsuperior",
    "parenrightsuperior",
    "twodotenleader",
    "onedotenleader",
    "zerooldstyle",
    "oneoldstyle",
    "twooldstyle",
    "threeoldstyle",
    "fouroldstyle",
    "fiveoldstyle",
    "sixoldstyle",
    "sevenoldstyle",
    "eightoldstyle",
    "nineoldstyle",
    "commasuperior",
    "threequartersemdash",
    "periodsuperior",
    "questionsmall",
    "asuperior",
    "bsuperior",
    "centsuperior",
    "dsuperior",
    "esuperior",
    "isuperior",
    "lsuperior",
    "msuperior",
    "nsuperior",
    "osuperior",
    "rsuperior",
    "ssuperior",
    "tsuperior",
    "ff",
    "ffi",
    "ffl",
    "parenleftinferior",
    "parenrightinferior",
    "Circumflexsmall",
    "hyphensuperior",
    "Gravesmall",
    "Asmall",
    "Bsmall",
    "Csmall",
    "Dsmall",
    "Esmall",
    "Fsmall",
    "Gsmall",
    "Hsmall",
    "Ismall",
    "Jsmall",
    "Ksmall",
    "Lsmall",
    "Msmall",
    "Nsmall",
    "Osmall",
    "Psmall",
    "Qsmall",
    "Rsmall",
    "Ssmall",
    "Tsmall",
    "Usmall",
    "Vsmall",
    "Wsmall",
    "Xsmall",
    "Ysmall",
    "Zsmall",
    "colonmonetary",
    "onefitted",
    "rupiah",
    "Tildesmall",
    "exclamdownsmall",
    "centoldstyle",
    "Lslashsmall",
    "Scaronsmall",
    "Zcaronsmall",
    "Dieresissmall",
    "Brevesmall",
    "Caronsmall",
    "Dotaccentsmall",
    "Macronsmall",
    "figuredash",
    "hypheninferior",
    "Ogoneksmall",
    "Ringsmall",
    "Cedillasmall",
    "questiondownsmall",
    "oneeighth",
    "threeeighths",
    "fiveeighths",
    "seveneighths",
    "onethird",
    "twothirds",
    "zerosuperior",
    "foursuperior",
    "fivesuperior",
    "sixsuperior",
    "sevensuperior",
    "eightsuperior",
    "ninesuperior",
    "zeroinferior",
    "oneinferior",
    "twoinferior",
    "threeinferior",
    "fourinferior",
    "fiveinferior",
    "sixinferior",
    "seveninferior",
    "eightinferior",
    "nineinferior",
    "centinferior",
    "dollarinferior",
    "periodinferior",
    "commainferior",
    "Agravesmall",
    "Aacutesmall",
    "Acircumflexsmall",
    "Atildesmall",
    "Adieresissmall",
    "Aringsmall",
    "AEsmall",
    "Ccedillasmall",
    "Egravesmall",
    "Eacutesmall",
    "Ecircumflexsmall",
    "Edieresissmall",
    "Igravesmall",
    "Iacutesmall",
    "Icircumflexsmall",
    "Idieresissmall",
    "Ethsmall",
    "Ntildesmall",
    "Ogravesmall",
    "Oacutesmall",
    "Ocircumflexsmall",
    "Otildesmall",
    "Odieresissmall",
    "OEsmall",
    "Oslashsmall",
    "Ugravesmall",
    "Uacutesmall",
    "Ucircumflexsmall",
    "Udieresissmall",
    "Yacutesmall",
    "Thornsmall",
    "Ydieresissmall",
    "001.000",
    "001.001",
    "001.002",
    "001.003",
    "Black",
    "Bold",
    "Book",
    "Light",
    "Medium",
    "Regular",
    "Roman",
    "Semibold",
};

// ---- Outlines ------------------------------------------------------------

enum { DEEP = 10 };  // subroutines, or parts of parts
typedef struct {
    Index subrs;
    double usual, nominal;
    Matrix grid;
} Private;
struct Shapes {
    Bytes file;
    int count;
    Matrix grid;    // from the points of the outlines to units of the text
    double across;  // of the table with the advances, if a compact font has one
    bool compact, keyed;
    // TrueType
    Bytes glyf, loca, hmtx, post;
    bool wide_loca;
    unsigned metrics;
    uint32_t *text;  // where "post" keeps the names that are not among the usual ones
    size_t texts;
    // A compact font
    Index glyphs, global, strings;
    size_t select;  // which part of a font with keys a glyph is in
    Private *part;
    int parts;
    uint16_t *place;  // of a character, if they have numbers
    size_t places;
    struct Named {
        uint32_t hash;
        uint16_t sid, gid;
    } *named;  // an open table, a power of two long
    size_t room;
    // A Type 1 program, with its private part deciphered
    struct Letter {
        Bytes name, code;
    } *letter;
    Bytes *subr;
    int subrs, skip;  // and the random bytes before each piece of code, -1 if it is not enciphered
};

int shapes_count(const Shapes *s) { return s->count; }

// Some old East Asian fonts have strokes that only their instructions move to
// where they belong. Those fonts are known by the length of the code that they
// share, which is either enormous or one of these.
static bool instructed(Bytes file)
{
    static const uint16_t known[] = {229, 321, 358, 413, 450, 459, 496};
    size_t n = sfnt_table(file, "fpgm").len;
    for (size_t i = 0; i < sizeof known / sizeof *known; ++i)
        if (n == known[i]) return true;
    return n > 20000;
}

// All of a table that says less than it holds, if there is room for it before the next one.
static Bytes whole_table(Bytes file, Bytes table, size_t needed)
{
    if (!table.len || table.len >= needed) return table;
    const size_t at = (size_t)(table.data - file.data), start = sfnt_start(file, 0);
    size_t end = file.len;
    for (unsigned i = 0; i < half(file, start + 4); ++i) {
        const size_t other = full(file, start + 20 + 16 * (size_t)i);
        if (other > at && other < end) end = other;
    }
    return needed <= end - at ? piece(file, at, needed) : table;
}

static bool open_outlines(Shapes *s)
{
    Bytes head = sfnt_table(s->file, "head"), top = sfnt_table(s->file, "maxp"), across = sfnt_table(s->file, "hhea");
    s->glyf = sfnt_table(s->file, "glyf");
    s->loca = sfnt_table(s->file, "loca");
    s->hmtx = sfnt_table(s->file, "hmtx");
    s->metrics = half(across, 34);
    s->count = (int)half(top, 4);
    unsigned em = half(head, 18);
    s->wide_loca = half(head, 50);
    if (head.len < 54 || across.len < 36 || !sfnt_entry(s->file, 0, "glyf") || !s->loca.len || !s->count || em < 16 ||
        em > 16384 || instructed(s->file))
        return false;
    s->loca = whole_table(s->file, s->loca, (size_t)(s->count + 1) * (s->wide_loca ? 4 : 2));
    s->grid = (Matrix){1. / em, 0, 0, 1. / em, 0, 0};
    return true;
}

static void metrics_of(const Shapes *s, unsigned gid, int *advance, int *bearing)
{
    size_t k = s->metrics, at = 4 * (size_t)gid;
    *advance = *bearing = 0;
    if (!k) return;
    if (gid >= k) at = 4 * (k - 1);
    if (at + (gid < k ? 4 : 2) > s->hmtx.len) return;
    *advance = (int)half(s->hmtx, at);
    if (gid >= k) at += 2 + 2 * (gid - k);
    *bearing = (int16_t)half(s->hmtx, at + 2);
}

typedef struct {
    float x, y;
    bool on;
} Dot;
typedef struct {
    Arena arena;
    Dot *dot;
    int *last;  // points of the contours
    int n, contours, room, spare;
    int shift, advance, budget;
} Contours;

static bool make_room(Contours *c, int points, int contours)
{
    if (c->n + points > c->room) {
        int room = 2 * (c->n + points) + 64;
        Dot *v = room < 1 << 20 ? take(&c->arena, (size_t)room, sizeof *v) : NULL;
        if (!v) return false;
        if (c->n) memcpy(v, c->dot, (size_t)c->n * sizeof *v);
        c->dot = v;
        c->room = room;
    }
    if (c->contours + contours > c->spare) {
        int spare = 2 * (c->contours + contours) + 16;
        int *v = take(&c->arena, (size_t)spare, sizeof *v);
        if (!v) return false;
        if (c->contours) memcpy(v, c->last, (size_t)c->contours * sizeof *v);
        c->last = v;
        c->spare = spare;
    }
    return true;
}

static bool simple_shape(Contours *c, Bytes g, int contours)
{
    enum { ON = 1, SHORT_X = 2, SHORT_Y = 4, AGAIN = 8, SAME_X = 16, SAME_Y = 32 };
    const Byte *p = g.data + 10, *end = g.data + g.len;
    if (end - p < 2 * contours + 2 || !make_room(c, 0, contours)) return false;
    int n = 0;
    for (int i = 0; i < contours; ++i, p += 2) {
        int last = p[0] << 8 | p[1];
        if (last < n) return false;
        n = last + 1;
        c->last[c->contours + i] = c->n + last;
    }
    int code = p[0] << 8 | p[1];
    p += 2;
    if (end - p < code || !make_room(c, n, 0)) return false;
    p += code;
    Dot *v = c->dot + c->n;
    const Byte *flags = p;
    size_t xs = 0, ys = 0;
    for (int i = 0; i < n;) {
        if (p == end) return false;
        unsigned f = *p++;
        int run = 1;
        if (f & AGAIN) {
            if (p == end) return false;
            run += *p++;
        }
        if (run > n - i) return false;
        i += run;
        xs += (size_t)run * (f & SHORT_X ? 1 : f & SAME_X ? 0 : 2);
        ys += (size_t)run * (f & SHORT_Y ? 1 : f & SAME_Y ? 0 : 2);
    }
    if ((size_t)(end - p) < xs + ys) return false;
    const Byte *across = p, *up = p + xs;
    int x = 0, y = 0;
    for (int i = 0; i < n;) {
        unsigned f = *flags++;
        int run = f & AGAIN ? 1 + *flags++ : 1;
        for (; run; --run, ++i) {
            if (f & SHORT_X) x += f & SAME_X ? *across++ : -*across++;
            else if (!(f & SAME_X)) {
                x += (int16_t)(across[0] << 8 | across[1]);
                across += 2;
            }
            if (f & SHORT_Y) y += f & SAME_Y ? *up++ : -*up++;
            else if (!(f & SAME_Y)) {
                y += (int16_t)(up[0] << 8 | up[1]);
                up += 2;
            }
            v[i] = (Dot){(float)x, (float)y, f & ON};
        }
    }
    c->n += n;
    c->contours += contours;
    return true;
}

static bool gather(const Shapes *s, Contours *c, unsigned gid, int depth)
{
    enum { WORDS = 1, OFFSETS = 2, SCALE = 8, MORE = 32, TWO_SCALES = 64, MATRIX = 128, METRICS = 512, SCALED = 2048 };
    if (gid >= (unsigned)s->count || depth > DEEP || --c->budget < 0) return false;
    // The glyphs that a subset does not have can be missing in this table as well.
    size_t wide = s->wide_loca ? 4 : 2, from = 0, to = 0;
    if ((gid + 2) * wide <= s->loca.len) {
        from = s->wide_loca ? full(s->loca, gid * wide) : 2 * half(s->loca, gid * wide);
        to = s->wide_loca ? full(s->loca, gid * wide + 4) : 2 * half(s->loca, gid * wide + 2);
    }
    int bearing;
    metrics_of(s, gid, &c->advance, &bearing);
    c->shift = bearing;
    if (from == to) return true;
    // Glyphs can lie in any order: this one says itself how long it is.
    if (to < from || to > s->glyf.len) to = s->glyf.len;
    if (from >= to || to - from < 10) return false;
    Bytes g = piece(s->glyf, from, to - from);
    int contours = (int16_t)half(g, 0);
    c->shift = bearing - (int16_t)half(g, 2);
    if (contours >= 0) return !contours || simple_shape(c, g, contours);
    const int shift = c->shift, advance = c->advance, start = c->n;
    int own_shift = shift, own_advance = advance;
    unsigned flags;
    size_t at = 10;
    do {
        if (at + 6 > g.len) return false;
        flags = half(g, at);
        unsigned part = half(g, at + 2);
        at += 4;
        int one, two;
        if (flags & WORDS) {
            one = flags & OFFSETS ? (int16_t)half(g, at) : (int)half(g, at);
            two = flags & OFFSETS ? (int16_t)half(g, at + 2) : (int)half(g, at + 2);
            at += 4;
        } else {
            one = flags & OFFSETS ? (int8_t)byte_at(g, at) : (int)byte_at(g, at);
            two = flags & OFFSETS ? (int8_t)byte_at(g, at + 1) : (int)byte_at(g, at + 1);
            at += 2;
        }
        double m[4] = {1, 0, 0, 1};  // xx yx xy yy
        int given = flags & SCALE ? 1 : flags & TWO_SCALES ? 2 : flags & MATRIX ? 4 : 0;
        if (at + 2 * (size_t)given > g.len) return false;
        for (int i = 0; i < given; ++i, at += 2) m[given == 2 ? 3 * i : i] = (int16_t)half(g, at) / 16384.;
        if (given == 1) m[3] = m[0];
        int first = c->n;
        if (!gather(s, c, part, depth + 1)) return false;
        if (flags & METRICS) {
            own_shift = c->shift;
            own_advance = c->advance;
        }
        if (given)
            for (int i = first; i < c->n; ++i) {
                Dot *d = c->dot + i;
                double x = d->x, y = d->y;
                d->x = (float)(m[0] * x + m[2] * y);
                d->y = (float)(m[1] * x + m[3] * y);
            }
        double x = one, y = two;
        if (!(flags & OFFSETS)) {
            // A point of this part goes onto one of those before.
            if (one >= first - start || two >= c->n - first) return false;
            const Dot *p = c->dot + start + one, *q = c->dot + first + two;
            x = p->x - q->x;
            y = p->y - q->y;
        } else if (given && flags & SCALED) {
            x *= hypot(m[0], m[2]);
            y *= hypot(m[1], m[3]);
        }
        if (x || y)
            for (int i = first; i < c->n; ++i) {
                c->dot[i].x = (float)(c->dot[i].x + x);
                c->dot[i].y = (float)(c->dot[i].y + y);
            }
    } while (flags & MORE);
    c->shift = own_shift;
    c->advance = own_advance;
    return true;
}

// Between two points off the curve there is one on it, half way.
static bool conics(const Contours *c, double unit, Builder *out)
{
    for (int k = 0, from = 0; k < c->contours; from = c->last[k++] + 1) {
        const Dot *v = c->dot + from;
        int n = c->last[k] - from + 1, first = 0;
#define AT(d) (Point){((d).x + c->shift) * unit, (d).y * unit}
        Point start, now, off = {0};
        int left = n;
        if (v->on) {
            start = AT(*v);
            first = 1;
            --left;
        } else if (v[n - 1].on) {
            start = AT(v[n - 1]);
            --left;
        } else {
            Point a = AT(*v), b = AT(v[n - 1]);
            start = (Point){(a.x + b.x) / 2, (a.y + b.y) / 2};
        }
        now = start;
        if ((out->n && !close_path(out)) || !vertex(out, MOVE, start.x, start.y)) return false;
        bool bent = false;
        for (int i = 0; i <= left; ++i) {
            bool on = true;
            Point p = start;
            if (i < left) {
                const Dot *d = v + first + i;
                on = d->on;
                p = AT(*d);
            }
            Point to = p;
            if (bent) {
                if (!on) to = (Point){(off.x + p.x) / 2, (off.y + p.y) / 2};
                if (!cubic(out, (Point){now.x + (off.x - now.x) * 2 / 3, now.y + (off.y - now.y) * 2 / 3},
                           (Point){to.x + (off.x - to.x) * 2 / 3, to.y + (off.y - to.y) * 2 / 3}, to))
                    return false;
                now = to;
            } else if (on) {
                if ((p.x != now.x || p.y != now.y) && !vertex(out, LINE, p.x, p.y)) return false;
                now = p;
            }
            bent = !on;
            off = p;
        }
#undef AT
    }
    return !out->n || close_path(out);
}

// Numbers and operators of a dictionary, one after the other. -1 at its end.
static int entry(Bytes d, size_t *i, double *v, int *n)
{
    *n = 0;
    while (*i < d.len) {
        unsigned b = d.data[(*i)++];
        double x;
        if (b >= 32 && b <= 246) x = (int)b - 139;
        else if (b >= 247 && b <= 250) x = (int)(b - 247) * 256 + (int)byte_at(d, (*i)++) + 108;
        else if (b >= 251 && b <= 254) x = -(int)(b - 251) * 256 - (int)byte_at(d, (*i)++) - 108;
        else if (b == 28) {
            x = (int16_t)half(d, *i);
            *i += 2;
        } else if (b == 29) {
            x = (int32_t)full(d, *i);
            *i += 4;
        } else if (b == 30) {
            static const char *const digit_of[] = {"0", "1", "2", "3", "4",  "5", "6", "7",
                                                   "8", "9", ".", "E", "E-", "",  "-"};
            char text[64] = "";
            size_t k = 0;
            for (bool more = true; more && *i < d.len;) {
                unsigned two = d.data[(*i)++];
                for (int j = 4; more && j >= 0; j -= 4) {
                    unsigned c = two >> j & 15;
                    more = c != 15;
                    if (more && k < sizeof text - 3)
                        for (const char *p = digit_of[c]; *p; ++p) text[k++] = *p;
                }
            }
            text[k] = 0;
            x = strtod(text, NULL);
        } else return b == 12 ? 256 + (int)byte_at(d, (*i)++) : (int)b;
        if (*n < 48) v[(*n)++] = x;
    }
    return -1;
}

static Bytes item_of(Bytes c, const Index *x, size_t i)
{
    if (i >= x->count) return (Bytes){0};
    unsigned shift = 32 - 8 * (unsigned)x->size;
    size_t from = full(c, x->offsets + i * x->size) >> shift, to = full(c, x->offsets + (i + 1) * x->size) >> shift;
    if (from < 1 || to < from || x->data + to > x->end) return (Bytes){0};
    return piece(c, x->data + from, to - from);
}

static bool private_part(Bytes c, const double *place, Private *p)
{
    *p = (Private){0};
    if (!(place[0] >= 0 && place[1] >= 0 && place[0] + place[1] <= (double)c.len)) return false;
    size_t at = (size_t)place[1], own = 0;
    Bytes d = piece(c, at, (size_t)place[0]);
    double v[48];
    int n, op;
    for (size_t i = 0; (op = entry(d, &i, v, &n)) >= 0;) {
        if (!n) continue;
        if (op == 19 && v[n - 1] > 0 && v[n - 1] < 1e9) own = (size_t)v[n - 1];
        if (op == 20) p->usual = v[n - 1];
        if (op == 21) p->nominal = v[n - 1];
    }
    return !own || index_at(c, at + own, &p->subrs);
}

static Matrix six(const double *v) { return (Matrix){v[0], v[1], v[2], v[3], v[4], v[5]}; }

// Slanted, narrow and shifted fonts have other matrices than most. Upside down or out of all proportion is not for us.
static bool usual_matrix(Matrix m)
{
    return m.d > 1e-5 && m.d < .1 && m.a > .05 * m.d && m.a < 20 * m.d && fabs(m.b) < 5 * m.d && fabs(m.c) < 5 * m.d &&
           fabs(m.e) < 100 && fabs(m.f) < 100;
}

static bool same_step(Matrix m, double step)
{ return fabs(m.a - step) < 1e-3 * step && fabs(m.d - m.a) < 1e-6 * step && !m.b && !m.c && !m.e && !m.f; }

static bool open_compact(Shapes *s, Arena *a, bool bare, unsigned em)
{
    Index names, tops, fonts;
    Bytes c = s->file;
    Cff font;
    if (!cff_font(c, &font) || !index_at(c, byte_at(c, 2), &names) || !index_at(c, names.end, &tops) ||
        !index_at(c, tops.end, &s->strings) || !index_at(c, s->strings.end, &s->global))
        return false;
    double v[48], own[2] = {0};
    size_t outlines = 0, array = 0;
    bool matrix = false;
    int n, op;
    Bytes d = item_of(c, &tops, 0);
    for (size_t i = 0; (op = entry(d, &i, v, &n)) >= 0;) {
        size_t at = n && v[n - 1] > 0 && v[n - 1] < 1e9 ? (size_t)v[n - 1] : 0;
        if (op == 17) outlines = at;
        if (op == 18 && n >= 2) {
            own[0] = v[n - 2];
            own[1] = v[n - 1];
        }
        if (op == 256 + 36) array = at;
        if (op == 256 + 37) s->select = at;
        if (op == 256 + 6 && at != 2) return false;  // of Type 1
        if (op == 256 + 7) {
            matrix = true;
            if (n != 6) return false;
            s->grid = six(v);
        }
    }
    if (!index_at(c, outlines, &s->glyphs) || !s->glyphs.count || s->glyphs.count > 65535 ||
        s->glyphs.count != font.glyphs)
        return false;
    s->count = (int)s->glyphs.count;
    s->keyed = font.keyed;
    const double step = bare ? .001 : 1. / em;
    if (!matrix) s->grid = (Matrix){step, 0, 0, step, 0, 0};
    else if (!bare && em != 1000 && (font.keyed || !same_step(s->grid, step))) return false;
    if (!font.keyed) {
        s->part = take(a, 1, sizeof *s->part);
        if (!s->part || !usual_matrix(s->grid) || !private_part(c, own, s->part)) return false;
        s->part->grid = s->grid;
        return true;
    }
    unsigned format = byte_at(c, s->select);
    if (!array || !s->select || (format && format != 3) || !index_at(c, array, &fonts) || !fonts.count ||
        fonts.count > 256)
        return false;
    s->part = take(a, fonts.count, sizeof *s->part);
    s->parts = (int)fonts.count;
    if (!s->part) return false;
    for (size_t k = 0; k < fonts.count; ++k) {
        d = item_of(c, &fonts, k);
        own[0] = own[1] = 0;
        Matrix grid = s->grid;
        for (size_t i = 0; (op = entry(d, &i, v, &n)) >= 0;) {
            if (op == 18 && n >= 2) {
                own[0] = v[n - 2];
                own[1] = v[n - 1];
            }
            if (op == 256 + 7 && n != 6) return false;
            if (op == 256 + 7) grid = matrix ? concat(s->grid, six(v)) : six(v);
        }
        if (!usual_matrix(grid) || !private_part(c, own, s->part + k)) return false;
        s->part[k].grid = grid;
    }
    if (!bare) return true;
    // Such a font is asked for characters.
    s->places = 65536;
    s->place = mem_zero(s->places, sizeof *s->place);
    if (!s->place || !adopt(a, s->place)) {
        mem_free(s->place);
        s->place = NULL;
        return false;
    }
    return cff_names(c, &font, keep_glyph, s->place);
}

static int part_of(const Shapes *s, unsigned gid)
{
    if (!s->keyed) return 0;
    if (!byte_at(s->file, s->select)) return (int)byte_at(s->file, s->select + 1 + gid);
    unsigned low = 0, high = half(s->file, s->select + 1);
    while (high - low > 1) {
        unsigned middle = (low + high) / 2;
        if (gid < half(s->file, s->select + 3 + 3 * (size_t)middle)) high = middle;
        else low = middle;
    }
    return (int)byte_at(s->file, s->select + 5 + 3 * (size_t)low);
}

// Type 2 charstrings, Adobe Technical Note 5177.
typedef struct {
    const Shapes *s;
    const Private *own;
    Builder *out;
    double v[48], x, y, wide;
    Matrix grid;
    int n, stems, budget;
    bool measured, moved;  // a contour begins with the next line
    bool composed;         // part of an accented letter
} Strokes;

static void measure(Strokes *t, bool given)
{
    if (t->measured) return;
    t->measured = true;
    t->wide = t->own->usual;
    if (!given) return;
    t->wide = t->own->nominal + t->v[0];
    memmove(t->v, t->v + 1, (size_t)--t->n * sizeof *t->v);
}

static void move_pen(Strokes *t, double dx, double dy)
{
    t->x += dx;
    t->y += dy;
    t->moved = true;
}

static bool end_contour(Strokes *t)
{
    Builder *b = t->out;
    if (!b->n || b->v[b->n - 1].verb == CLOSE) return true;
    Point first = b->v[b->first].p, last = b->v[b->n - 1].p;
    return (first.x == last.x && first.y == last.y ? true : vertex(b, LINE, first.x, first.y)) && close_path(b);
}

static bool begin(Strokes *t)
{
    if (!t->moved) return t->out->n > 0;
    t->moved = false;
    const Point p = map(t->grid, t->x, t->y);
    return end_contour(t) && vertex(t->out, MOVE, p.x, p.y);
}

static bool line_by(Strokes *t, double dx, double dy)
{
    if (!dx && !dy) return true;
    if (!begin(t)) return false;
    t->x += dx;
    t->y += dy;
    const Point p = map(t->grid, t->x, t->y);
    return vertex(t->out, LINE, p.x, p.y);
}

static bool curve_by(Strokes *t, double ax, double ay, double bx, double by, double cx, double cy)
{
    const Matrix m = t->grid;
    if (!begin(t)) return false;
    ax += t->x;
    ay += t->y;
    bx += ax;
    by += ay;
    t->x = bx + cx;
    t->y = by + cy;
    return cubic(t->out, map(m, ax, ay), map(m, bx, by), map(m, t->x, t->y));
}

static bool compose(Strokes *t, double x, double y, double base, double accent);

enum { FAILED, GOES_ON, ENDED };
static int strokes(Strokes *t, Bytes code, int depth)
{
    const Shapes *s = t->s;
    double *v = t->v;
    for (size_t i = 0; i < code.len;) {
        unsigned b = code.data[i++];
        if (--t->budget < 0) return FAILED;
        if (b >= 32 || b == 28) {
            double x;
            if (b == 28) {
                x = (int16_t)half(code, i);
                i += 2;
            } else if (b <= 246) x = (int)b - 139;
            else if (b <= 250) x = (int)(b - 247) * 256 + (int)byte_at(code, i++) + 108;
            else if (b <= 254) x = -(int)(b - 251) * 256 - (int)byte_at(code, i++) - 108;
            else {
                x = (int32_t)full(code, i) / 65536.;
                i += 4;
            }
            if (t->n == 48) return FAILED;
            v[t->n++] = x;
            continue;
        }
        int n = t->n, k = 0;
        bool ok = true;
        switch (b) {
        case 1:
        case 3:
        case 18:
        case 23:  // stems
            measure(t, n & 1);
            t->stems += t->n / 2;
            break;
        case 19:
        case 20:  // which of them count
            measure(t, n & 1);
            t->stems += t->n / 2;
            i += (size_t)(t->stems + 7) / 8;
            break;
        case 21:
            measure(t, n > 2);
            if ((n = t->n) < 2) return FAILED;
            move_pen(t, v[n - 2], v[n - 1]);
            break;
        case 22:
        case 4:
            measure(t, n > 1);
            if ((n = t->n) < 1) return FAILED;
            move_pen(t, b == 22 ? v[n - 1] : 0, b == 22 ? 0 : v[n - 1]);
            break;
        case 5:
            if (n & 1) return FAILED;
            for (; ok && k < n; k += 2) ok = line_by(t, v[k], v[k + 1]);
            break;
        case 6:
        case 7: {
            bool across = b == 6;
            for (; ok && k < n; ++k, across = !across) ok = line_by(t, across ? v[k] : 0, across ? 0 : v[k]);
            break;
        }
        case 8:
        case 24:
            if (n % 6 != (b == 24 ? 2 : 0)) return FAILED;
            for (; ok && k + 6 <= n; k += 6) ok = curve_by(t, v[k], v[k + 1], v[k + 2], v[k + 3], v[k + 4], v[k + 5]);
            if (ok && b == 24) ok = line_by(t, v[k], v[k + 1]);
            break;
        case 25:
            if (n < 6 || n & 1) return FAILED;
            for (; ok && k + 6 < n; k += 2) ok = line_by(t, v[k], v[k + 1]);
            ok = ok && curve_by(t, v[k], v[k + 1], v[k + 2], v[k + 3], v[k + 4], v[k + 5]);
            break;
        case 26:
        case 27: {
            bool up = b == 26;
            if (n % 4 > 1) return FAILED;
            double side = n & 1 ? v[k++] : 0;
            for (; ok && k < n; k += 4, side = 0)
                ok = up ? curve_by(t, side, v[k], v[k + 1], v[k + 2], 0, v[k + 3])
                        : curve_by(t, v[k], side, v[k + 1], v[k + 2], v[k + 3], 0);
            break;
        }
        case 30:
        case 31: {
            bool across = b == 31;
            if (n % 4 > 1) return FAILED;
            for (; ok && k + 4 <= n; k += 4, across = !across) {
                double rest = n - k == 5 ? v[k + 4] : 0;
                ok = across ? curve_by(t, v[k], 0, v[k + 1], v[k + 2], rest, v[k + 3])
                            : curve_by(t, 0, v[k], v[k + 1], v[k + 2], v[k + 3], rest);
            }
            break;
        }
        case 10:
        case 29: {
            const Index *subrs = b == 10 ? &t->own->subrs : &s->global;
            if (!n || depth == DEEP) return FAILED;
            double which = v[--t->n] + (subrs->count < 1240 ? 107 : subrs->count < 33900 ? 1131 : 32768);
            if (!(which >= 0 && which < (double)subrs->count) || which != floor(which)) return FAILED;
            int state = strokes(t, item_of(s->file, subrs, (size_t)which), depth + 1);
            if (state != GOES_ON) return state;
            continue;
        }
        case 11: return depth ? GOES_ON : FAILED;
        case 14:
            measure(t, n == 1 || n == 5);
            if (!t->n) return ENDED;
            return t->n == 4 && compose(t, v[0], v[1], v[2], v[3]) ? ENDED : FAILED;
        case 12: {
            unsigned more = byte_at(code, i++);
            if (more == 34 && n == 7)
                ok = curve_by(t, v[0], 0, v[1], v[2], v[3], 0) && curve_by(t, v[4], 0, v[5], -v[2], v[6], 0);
            else if (more == 35 && n == 13)
                ok = curve_by(t, v[0], v[1], v[2], v[3], v[4], v[5]) &&
                     curve_by(t, v[6], v[7], v[8], v[9], v[10], v[11]);
            else if (more == 36 && n == 9)
                ok = curve_by(t, v[0], v[1], v[2], v[3], v[4], 0) &&
                     curve_by(t, v[5], 0, v[6], v[7], v[8], -(v[1] + v[3] + v[7]));
            else if (more == 37 && n == 11) {
                double x = v[0] + v[2] + v[4] + v[6] + v[8], y = v[1] + v[3] + v[5] + v[7] + v[9];
                bool across = fabs(x) > fabs(y);
                ok = curve_by(t, v[0], v[1], v[2], v[3], v[4], v[5]) &&
                     curve_by(t, v[6], v[7], v[8], v[9], across ? v[10] : -x, across ? -y : v[10]);
            } else if (more) return FAILED;  // arithmetic, but for an old hint
            break;
        }
        default: return FAILED;
        }
        if (!ok) return FAILED;
        t->n = 0;
    }
    if (depth) return GOES_ON;
    measure(t, false);
    return ENDED;
}

// The codes of the standard encoding whose names follow on each other in the
// list of standard strings, from the second one on.
static int standard_code(int code)
{
    static const Byte runs[][2] = {{32, 95}, {161, 15}, {177, 4}, {182, 8}, {191, 1}, {193, 8}, {202, 2},
                                   {205, 4}, {225, 1},  {227, 1}, {232, 4}, {241, 1}, {245, 1}, {248, 4}};
    int sid = 1;
    for (size_t i = 0; i < sizeof runs / sizeof *runs; ++i) {
        if (code >= runs[i][0] && code < runs[i][0] + runs[i][1]) return sid + code - runs[i][0];
        sid += runs[i][1];
    }
    return 0;
}

// Type 1 charstrings, Adobe Type 1 Font Format, chapter 6. Each piece of code
// is enciphered by itself.
typedef struct {
    Strokes t;
    double flex[14], stack[4], bearing;
    int flexed, held;
    bool flexing;
} Letters;
static int letters(Letters *l, Bytes code, int depth)
{
    Strokes *t = &l->t;
    const Shapes *s = t->s;
    double *v = t->v;
    unsigned key = 4330;
    size_t i = 0;
    const unsigned secret = s->skip < 0 ? 0 : 255;
#define NEXT(b)                                     \
    do {                                            \
        if (i >= code.len) return FAILED;           \
        unsigned c_ = code.data[i++];               \
        b = c_ ^ (key >> 8 & secret);               \
        key = ((c_ + key) * 52845 + 22719) & 65535; \
    } while (0)
    unsigned b;
    for (int k = 0; k < s->skip; ++k) NEXT(b);
    while (i < code.len) {
        NEXT(b);
        if (--t->budget < 0) return FAILED;
        if (b >= 32) {
            double x;
            unsigned c;
            if (b <= 246) x = (int)b - 139;
            else if (b < 255) {
                NEXT(c);
                x = b <= 250 ? (int)(b - 247) * 256 + (int)c + 108 : -(int)(b - 251) * 256 - (int)c - 108;
            } else {
                uint32_t all = 0;
                for (int k = 0; k < 4; ++k) {
                    NEXT(c);
                    all = all << 8 | c;
                }
                x = (int32_t)all;
            }
            if (t->n == 24) return FAILED;
            v[t->n++] = x;
            continue;
        }
        const int n = t->n;
        bool ok = true;
        double dx = 0, dy = 0;
        switch (b) {
        case 1:
        case 3: break;
        case 4:
        case 21:
        case 22:
            if (n < (b == 21 ? 2 : 1)) return FAILED;
            if (b == 21) {
                dx = v[n - 2];
                dy = v[n - 1];
            } else if (b == 4) dy = v[n - 1];
            else dx = v[n - 1];
            if (!l->flexing) {
                move_pen(t, dx, dy);
                break;
            }
            t->x += dx;
            t->y += dy;
            break;
        case 5:
            if (n != 2) return FAILED;
            ok = line_by(t, v[0], v[1]);
            break;
        case 6:
            if (n != 1) return FAILED;
            ok = line_by(t, v[0], 0);
            break;
        case 7:
            if (n != 1) return FAILED;
            ok = line_by(t, 0, v[0]);
            break;
        case 8:
            if (n != 6) return FAILED;
            ok = curve_by(t, v[0], v[1], v[2], v[3], v[4], v[5]);
            break;
        case 30:
            if (n != 4) return FAILED;
            ok = curve_by(t, 0, v[0], v[1], v[2], v[3], 0);
            break;
        case 31:
            if (n != 4) return FAILED;
            ok = curve_by(t, v[0], 0, v[1], v[2], 0, v[3]);
            break;
        case 9:
            // The pen stays where it is, and the next contour may start there.
            ok = !t->out->n || end_contour(t);
            t->moved = true;
            break;
        case 10: {
            if (!n || depth == DEEP) return FAILED;
            double which = v[--t->n];
            if (!(which >= 0 && which < s->subrs) || which != floor(which) || !s->subr[(int)which].data) return FAILED;
            int state = letters(l, s->subr[(int)which], depth + 1);
            if (state != GOES_ON) return state;
            continue;
        }
        case 11: return depth ? GOES_ON : FAILED;
        case 13:
            if (n != 2) return FAILED;
            l->bearing = v[0];
            t->wide = v[1];
            t->x += v[0];
            t->moved = true;
            break;
        case 14: return ENDED;
        case 12: {
            unsigned more;
            NEXT(more);
            if (more <= 2) break;  // hints
            if (more == 6) {
                if (n != 5) return FAILED;
                return compose(t, l->bearing + v[1] - v[0], v[2], v[3], v[4]) ? ENDED : FAILED;
            }
            if (more == 7) {
                if (n != 4) return FAILED;
                l->bearing = v[0];
                t->wide = v[2];
                t->x += v[0];
                t->y += v[1];
                t->moved = true;
                break;
            }
            if (more == 12) {
                if (n < 2 || !v[n - 1]) return FAILED;
                v[n - 2] /= v[n - 1];
                --t->n;
                continue;
            }
            if (more == 17) {
                if (!l->held || n == 24) return FAILED;
                v[t->n++] = l->stack[--l->held];
                continue;
            }
            if (more == 33) break;  // where the pen is at the end of a flex
            if (more != 16 || n < 2) return FAILED;
            const double what = v[n - 1], given = v[n - 2];
            if (!(given >= 0 && given <= n - 2)) return FAILED;
            t->n -= 2 + (int)given;
            const double *arg = v + t->n;
            l->held = 0;
            if (what == 1 && !given) {
                if (!begin(t)) return FAILED;
                l->flexing = true;
                l->flexed = 0;
            } else if (what == 2 && !given && l->flexing) {
                if (l->flexed == 14) return FAILED;
                l->flex[l->flexed++] = t->x;
                l->flex[l->flexed++] = t->y;
            } else if (what == 0 && given == 3 && l->flexing && l->flexed == 14) {
                // Seven points: the first one only served as a reference.
                const double *f = l->flex;
                l->flexing = false;
#define P(k) map(t->grid, f[2 * (k)], f[2 * (k) + 1])
                if (t->moved || !t->out->n || !cubic(t->out, P(1), P(2), P(3)) || !cubic(t->out, P(4), P(5), P(6)))
                    return FAILED;
#undef P
                l->stack[l->held++] = arg[2];
                l->stack[l->held++] = arg[1];
            } else if (what == 3 && given == 1) l->stack[l->held++] = arg[0];
            else return FAILED;
            continue;
        }
        default: return FAILED;
        }
        if (!ok) return FAILED;
        t->n = 0;
    }
#undef NEXT
    return depth ? GOES_ON : ENDED;
}

// One glyph at some place, after what is drawn already.
static bool draw_at(const Shapes *s, int gid, double x, double y, bool composed, Builder *out, double *wide)
{
    bool ok;
    if (s->letter) {
        Letters l = {.t = {.s = s,
                           .out = out,
                           .budget = composed ? 1 << 16 : 1 << 20,
                           .x = x,
                           .y = y,
                           .grid = s->grid,
                           .composed = composed}};
        ok = letters(&l, s->letter[gid].code, 0) == ENDED && (!out->n || end_contour(&l.t));
        *wide = l.t.wide * s->grid.a;
    } else {
        int part = part_of(s, (unsigned)gid);
        if (s->keyed && part >= s->parts) return false;
        Strokes t = {.s = s,
                     .own = s->part + part,
                     .out = out,
                     .budget = composed ? 1 << 16 : 1 << 20,
                     .x = x,
                     .y = y,
                     .grid = s->part[part].grid,
                     .composed = composed};
        ok = strokes(&t, item_of(s->file, &s->glyphs, (size_t)gid), 0) == ENDED && end_contour(&t);
        *wide = t.wide * t.grid.a;
    }
    return ok;
}

// A letter and an accent, both by their codes in the standard encoding.
static bool compose(Strokes *t, double x, double y, double base, double accent)
{
    double wide;
    if (t->composed || t->out->n || !(base >= 0 && base < 256 && accent >= 0 && accent < 256)) return false;
    int one = shapes_named(t->s, standard[standard_code((int)base)]),
        two = shapes_named(t->s, standard[standard_code((int)accent)]);
    return one > 0 && two > 0 && draw_at(t->s, one, 0, 0, true, t->out, &wide) &&
           draw_at(t->s, two, x, y, true, t->out, &wide);
}

// The names that the first glyphs of a TrueType font had on the Macintosh.
// The table "post" names the others.
enum { OLD_NAMES = 258 };
static const char old_name[OLD_NAMES][17] = {
    ".notdef",
    ".null",
    "nonmarkingreturn",
    "space",
    "exclam",
    "quotedbl",
    "numbersign",
    "dollar",
    "percent",
    "ampersand",
    "quotesingle",
    "parenleft",
    "parenright",
    "asterisk",
    "plus",
    "comma",
    "hyphen",
    "period",
    "slash",
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "colon",
    "semicolon",
    "less",
    "equal",
    "greater",
    "question",
    "at",
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "J",
    "K",
    "L",
    "M",
    "N",
    "O",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "U",
    "V",
    "W",
    "X",
    "Y",
    "Z",
    "bracketleft",
    "backslash",
    "bracketright",
    "asciicircum",
    "underscore",
    "grave",
    "a",
    "b",
    "c",
    "d",
    "e",
    "f",
    "g",
    "h",
    "i",
    "j",
    "k",
    "l",
    "m",
    "n",
    "o",
    "p",
    "q",
    "r",
    "s",
    "t",
    "u",
    "v",
    "w",
    "x",
    "y",
    "z",
    "braceleft",
    "bar",
    "braceright",
    "asciitilde",
    "Adieresis",
    "Aring",
    "Ccedilla",
    "Eacute",
    "Ntilde",
    "Odieresis",
    "Udieresis",
    "aacute",
    "agrave",
    "acircumflex",
    "adieresis",
    "atilde",
    "aring",
    "ccedilla",
    "eacute",
    "egrave",
    "ecircumflex",
    "edieresis",
    "iacute",
    "igrave",
    "icircumflex",
    "idieresis",
    "ntilde",
    "oacute",
    "ograve",
    "ocircumflex",
    "odieresis",
    "otilde",
    "uacute",
    "ugrave",
    "ucircumflex",
    "udieresis",
    "dagger",
    "degree",
    "cent",
    "sterling",
    "section",
    "bullet",
    "paragraph",
    "germandbls",
    "registered",
    "copyright",
    "trademark",
    "acute",
    "dieresis",
    "notequal",
    "AE",
    "Oslash",
    "infinity",
    "plusminus",
    "lessequal",
    "greaterequal",
    "yen",
    "mu",
    "partialdiff",
    "summation",
    "product",
    "pi",
    "integral",
    "ordfeminine",
    "ordmasculine",
    "Omega",
    "ae",
    "oslash",
    "questiondown",
    "exclamdown",
    "logicalnot",
    "radical",
    "florin",
    "approxequal",
    "Delta",
    "guillemotleft",
    "guillemotright",
    "ellipsis",
    "nonbreakingspace",
    "Agrave",
    "Atilde",
    "Otilde",
    "OE",
    "oe",
    "endash",
    "emdash",
    "quotedblleft",
    "quotedblright",
    "quoteleft",
    "quoteright",
    "divide",
    "lozenge",
    "ydieresis",
    "Ydieresis",
    "fraction",
    "currency",
    "guilsinglleft",
    "guilsinglright",
    "fi",
    "fl",
    "daggerdbl",
    "periodcentered",
    "quotesinglbase",
    "quotedblbase",
    "perthousand",
    "Acircumflex",
    "Ecircumflex",
    "Aacute",
    "Edieresis",
    "Egrave",
    "Iacute",
    "Icircumflex",
    "Idieresis",
    "Igrave",
    "Oacute",
    "Ocircumflex",
    "apple",
    "Ograve",
    "Uacute",
    "Ucircumflex",
    "Ugrave",
    "dotlessi",
    "circumflex",
    "tilde",
    "macron",
    "breve",
    "dotaccent",
    "ring",
    "cedilla",
    "hungarumlaut",
    "ogonek",
    "caron",
    "Lslash",
    "lslash",
    "Scaron",
    "scaron",
    "Zcaron",
    "zcaron",
    "brokenbar",
    "Eth",
    "eth",
    "Yacute",
    "yacute",
    "Thorn",
    "thorn",
    "minus",
    "multiply",
    "onesuperior",
    "twosuperior",
    "threesuperior",
    "onehalf",
    "onequarter",
    "threequarters",
    "franc",
    "Gbreve",
    "gbreve",
    "Idotaccent",
    "Scedilla",
    "scedilla",
    "Cacute",
    "cacute",
    "Ccaron",
    "ccaron",
    "dcroat",
};
// By its number in the table "post".
static Bytes old_string(const Shapes *s, unsigned which)
{
    if (which < OLD_NAMES) return (Bytes){(const Byte *)old_name[which], strnlen(old_name[which], sizeof *old_name)};
    which -= OLD_NAMES;
    return which < s->texts ? piece(s->post, s->text[which] + 1, s->post.data[s->text[which]]) : (Bytes){0};
}

static uint32_t hash_name(const Byte *p, size_t n)
{
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 16777619u;
    return h;
}

static Bytes string_of(const Shapes *s, unsigned sid)
{
    if (s->letter) return s->letter[sid].name;
    if (!s->compact) return old_string(s, sid);
    if (sid < STANDARD) return (Bytes){(const Byte *)standard[sid], strnlen(standard[sid], sizeof *standard)};
    return item_of(s->file, &s->strings, sid - STANDARD);
}

static bool enter_name(void *arg, unsigned sid, unsigned gid)
{
    Shapes *s = arg;
    Bytes text = string_of(s, sid);
    if (!text.len || !gid) return true;
    uint32_t h = hash_name(text.data, text.len);
    size_t i = h & (s->room - 1);
    // The first of several glyphs with one name is meant.
    for (; s->named[i].gid; i = (i + 1) & (s->room - 1)) {
        if (s->named[i].hash != h) continue;
        Bytes known = string_of(s, s->named[i].sid);
        if (known.len == text.len && !memcmp(known.data, text.data, text.len)) return true;
    }
    s->named[i] = (struct Named){h, (uint16_t)sid, (uint16_t)gid};
    return true;
}

int shapes_named(const Shapes *s, const char *text)
{
    if (!s->room) return 0;
    size_t n = strlen(text);
    uint32_t h = hash_name((const Byte *)text, n);
    for (size_t i = h & (s->room - 1); s->named[i].gid; i = (i + 1) & (s->room - 1)) {
        if (s->named[i].hash != h) continue;
        Bytes own = string_of(s, s->named[i].sid);
        if (own.len == n && !memcmp(own.data, text, n)) return s->named[i].gid;
    }
    return 0;
}

static bool name_room(Shapes *s, Arena *a, size_t names)
{
    for (s->room = 64; s->room < 2 * names;) s->room *= 2;
    s->named = take(a, s->room, sizeof *s->named);
    if (!s->named) return false;
    memset(s->named, 0, s->room * sizeof *s->named);
    return true;
}

// The table "post" has the usual names in their usual order, or says for each
// glyph which one it has. The names that are not usual follow then.
enum { ORDERED = 0x10000, NUMBERED = 0x20000, MOVED = 0x25000, LIST = 34 };
static unsigned name_of(Bytes post, unsigned gid)
{
    const uint32_t format = full(post, 0);
    return format == NUMBERED ? half(post, LIST + 2 * (size_t)gid)
           : format == MOVED  ? gid + (unsigned)(int8_t)byte_at(post, LIST + (size_t)gid)
                              : gid;
}

static bool open_names(Shapes *s, Arena *a)
{
    const Bytes post = s->post = sfnt_table(s->file, "post");
    const uint32_t format = full(post, 0);
    unsigned n = format == ORDERED ? OLD_NAMES : format == NUMBERED || format == MOVED ? half(post, 32) : 0;
    if (format == NUMBERED) {
        const size_t from = LIST + 2 * (size_t)n;
        for (size_t at = from; at < post.len && s->texts < 65536; at += 1 + (size_t)post.data[at]) ++s->texts;
        if (!(s->text = take(a, s->texts + 1, sizeof *s->text))) return false;
        for (size_t i = 0, at = from; i < s->texts; at += 1 + (size_t)post.data[at]) s->text[i++] = (uint32_t)at;
    }
    if (n > (unsigned)s->count) n = (unsigned)s->count;
    if (n && !name_room(s, a, n)) return false;
    for (unsigned g = 0; g < n; ++g) enter_name(s, name_of(post, g), g);
    return true;
}

bool shapes_names(const Shapes *s, bool (*see)(void *, Bytes name, unsigned gid), void *arg)
{
    for (size_t i = 0; i < s->room; ++i) {
        const struct Named *e = s->named + i;
        if (e->gid && !see(arg, string_of(s, e->sid), e->gid)) return false;
    }
    return true;
}

// The private part of a Type 1 program, enough of PostScript to find the code
// of the glyphs and of their subroutines in it.
typedef struct {
    const Byte *p, *end;
} Script;
static bool blank_space(Byte c) { return c == ' ' || (c >= 9 && c <= 13) || !c; }
static Bytes script_token(Script *s)
{
    for (;;) {
        while (s->p < s->end && blank_space(*s->p)) ++s->p;
        if (s->p == s->end || *s->p != '%') break;
        while (s->p < s->end && *s->p != '\r' && *s->p != '\n') ++s->p;
    }
    const Byte *from = s->p;
    if (s->p == s->end) return (Bytes){0};
    if (*s->p == '(') {
        for (int depth = 0; s->p < s->end;) {
            Byte c = *s->p++;
            if (c == '\\' && s->p < s->end) ++s->p;
            depth += c == '(' ? 1 : c == ')' ? -1 : 0;
            if (!depth) break;
        }
        return (Bytes){from, (size_t)(s->p - from)};
    }
    ++s->p;
    if (memchr("[]{}<>)", *from, 7)) return (Bytes){from, 1};
    while (s->p < s->end && !blank_space(*s->p) && !memchr("[]{}<>()/%", *s->p, 10)) ++s->p;
    return (Bytes){from, (size_t)(s->p - from)};
}
static bool same(Bytes b, const char *text) { return b.len == strlen(text) && !memcmp(b.data, text, b.len); }
static int whole(Bytes b)
{
    int v = 0;
    if (!b.len || b.len > 7) return -1;
    for (size_t i = 0; i < b.len; ++i) {
        if (b.data[i] < '0' || b.data[i] > '9') return -1;
        v = 10 * v + b.data[i] - '0';
    }
    return v;
}
// So many bytes, after the name of the procedure that reads them and one space.
static Bytes script_code(Script *s, int n)
{
    if (n < 0 || !script_token(s).len || s->end - s->p < (ptrdiff_t)n + 1) return (Bytes){0};
    Bytes b = {s->p + 1, (size_t)n};
    s->p += n + 1;
    return b;
}

static int hex_digit(Byte c)
{ return c >= '0' && c <= '9' ? c - '0' : (c | 32) >= 'a' && (c | 32) <= 'f' ? (c | 32) - 'a' + 10 : -1; }

static bool open_letters(Shapes *s, Arena *a)
{
    static const char start[] = "currentfile eexec", space[] = "/FontMatrix";
    const Byte *p = s->file.data, *end = p + s->file.len, *body = NULL;
    Script clear = {p, end};
    double m[6];
    int n = 0;
    for (const Byte *q = p; !body && (q = memchr(q, 'c', (size_t)(end - q))) && end - q > (ptrdiff_t)sizeof start + 4;
         ++q)
        if (!memcmp(q, start, sizeof start - 1)) body = q;
    if (!body) return false;
    clear.end = body;
    for (const Byte *q = p; !n && (q = memchr(q, '/', (size_t)(body - q))) && body - q > (ptrdiff_t)sizeof space; ++q) {
        if (memcmp(q, space, sizeof space - 1)) continue;
        clear.p = q + sizeof space - 1;
        script_token(&clear);
        for (; n < 6; ++n) {
            Bytes t = script_token(&clear);
            char text[32], *stop;
            if (!t.len || t.len >= sizeof text) return false;
            memcpy(text, t.data, t.len);
            text[t.len] = 0;
            m[n] = strtod(text, &stop);
            if (*stop) return false;
        }
    }
    if (!n) return false;
    s->grid = six(m);
    if (!usual_matrix(s->grid)) return false;
    for (body += sizeof start - 1; body < end && blank_space(*body);) ++body;
    if (end - body < 8) return false;
    bool hex = true;
    for (int i = 0; i < 4; ++i) hex = hex && hex_digit(body[i]) >= 0;
    Byte *plain = take(a, (size_t)(end - body), 1);
    if (!plain) return false;
    size_t len = 0;
    unsigned key = 55665;
    for (int high = -1; body < end; ++body) {
        unsigned c = *body;
        if (hex) {
            int d = hex_digit(*body);
            if (d < 0) {
                if (blank_space(*body)) continue;
                break;
            }
            if (high < 0) {
                high = d;
                continue;
            }
            c = (unsigned)(high << 4 | d);
            high = -1;
        }
        plain[len++] = (Byte)(c ^ key >> 8);
        key = ((c + key) * 52845 + 22719) & 65535;
    }
    if (len < 4) return false;
    Script in = {plain + 4, plain + len};
    s->skip = 4;
    int most = 0, bare = -1;
    for (Bytes t; (t = script_token(&in)).len;) {
        if (same(t, "/lenIV")) {
            t = script_token(&in);
            s->skip = whole(t);
            if (s->skip < 0 && !same(t, "-1")) return false;
        } else if (same(t, "/Subrs") && !s->subrs) {
            n = whole(script_token(&in));
            if (n < 0) continue;
            if (n > 1 << 16 || !(s->subr = take(a, (size_t)n + 1, sizeof *s->subr))) return false;
            memset(s->subr, 0, ((size_t)n + 1) * sizeof *s->subr);
            s->subrs = n;
            Script back = in;
            while ((t = script_token(&in)).len && t.data[0] != '/' && !same(t, "def") && !same(t, "ND") &&
                   !same(t, "|-")) {
                if (same(t, "dup")) {
                    int i = whole(script_token(&in)), size = whole(script_token(&in));
                    Bytes code = script_code(&in, size);
                    if (i < 0 || i >= n || !code.data) return false;
                    s->subr[i] = code;
                }
                back = in;
            }
            in = back;
        } else if (same(t, "/CharStrings")) {
            most = whole(script_token(&in));
            if (most < 0) continue;
            if (most > 65535 || !(s->letter = take(a, (size_t)most + 2, sizeof *s->letter))) return false;
            while ((t = script_token(&in)).len && !same(t, "end")) {
                if (t.data[0] != '/') continue;
                int size = whole(script_token(&in));
                Bytes code = script_code(&in, size);
                if (!code.data || s->count > most) return false;
                if (bare < 0 && same(t, "/.notdef")) bare = s->count;
                s->letter[s->count++] = (struct Letter){{t.data + 1, t.len - 1}, code};
            }
            break;
        }
    }
    // The library counts like this, and so has to be done here.
    if (!s->letter || !s->count || bare < 0) return false;
    struct Letter first = s->letter[0];
    s->letter[0] = s->letter[bare];
    s->letter[bare] = first;
    if (!name_room(s, a, (size_t)s->count)) return false;
    for (int i = 0; i < s->count; ++i) enter_name(s, (unsigned)i, (unsigned)i);
    return true;
}

// A Type 1 program from a PC comes in parts. In front of each are its kind and its length.
static Bytes join_parts(Arena *a, Bytes file)
{
    enum { TEXT = 1, BINARY = 2 };
    Byte *whole = take(a, file.len, 1);
    size_t n = 0, at = 0;
    while (whole && byte_at(file, at) == 128 && (byte_at(file, at + 1) == TEXT || byte_at(file, at + 1) == BINARY)) {
        size_t len = byte_at(file, at + 2) | byte_at(file, at + 3) << 8 | byte_at(file, at + 4) << 16 |
                     (size_t)byte_at(file, at + 5) << 24;
        at += 6;
        if (at >= file.len) break;
        if (len > file.len - at) len = file.len - at;
        memcpy(whole + n, file.data + at, len);
        n += len;
        at += len;
    }
    return (Bytes){whole, n};
}

const Shapes *shapes_open(Arena *a, Bytes program)
{
    Shapes *s = take(a, 1, sizeof *s);
    if (!s) return NULL;
    *s = (Shapes){.file = program};
    uint32_t tag = full(program, sfnt_start(program, 0));
    if (tag == 0x10000 || tag == 0x74727565) return open_outlines(s) && open_names(s, a) ? s : NULL;
    if (tag >> 16 == 0x8001) {
        s->file = join_parts(a, program);
        tag = full(s->file, 0);
        if (tag >> 16 != 0x2521) return NULL;
    }
    if (tag >> 16 == 0x2521) return open_letters(s, a) ? s : NULL;
    bool bare = tag != 0x4f54544f;
    unsigned em = 1000;
    if (bare && tag >> 24 != 1) return NULL;
    if (!bare) {
        Bytes head = sfnt_table(program, "head");
        em = half(head, 18);
        s->file = sfnt_table(program, "CFF ");
        if (head.len < 54 || em < 16 || em > 16384) return NULL;
        s->hmtx = sfnt_table(program, "hmtx");
        s->metrics = s->hmtx.len ? half(sfnt_table(program, "hhea"), 34) : 0;
        s->across = 1. / em;
    }
    s->compact = true;
    if (!open_compact(s, a, bare, em)) return NULL;
    Cff font;
    if (!s->keyed && cff_font(s->file, &font)) {
        if (!name_room(s, a, (size_t)s->count)) return NULL;
        if (!cff_names(s->file, &font, enter_name, s)) return NULL;
    }
    return s;
}

bool shapes_outline(const Shapes *s, int gid, Builder *out, double *wide)
{
    *wide = 0;
    if (gid < 0) return false;
    // A character or a glyph that is not there shows nothing and takes no room.
    if (s->place && gid && (gid >= (int)s->places || !(gid = s->place[gid]))) return true;
    if (gid >= s->count) return true;
    if (!s->compact && !s->letter) {
        Contours c = {.budget = 256};
        bool ok = gather(s, &c, (unsigned)gid, 0) && conics(&c, s->grid.a, out);
        *wide = c.advance * s->grid.a;
        reset(&c.arena);
        return ok;
    }
    if (!draw_at(s, gid, 0, 0, false, out, wide)) return false;
    if (s->compact && s->metrics) {
        int advance, bearing;
        metrics_of(s, (unsigned)gid, &advance, &bearing);
        *wide = advance * s->across;
    }
    return true;
}
