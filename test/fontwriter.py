# SPDX-License-Identifier: AGPL-3.0-or-later
"""Writes small fonts whose glyphs say their own number, and reads the numbers from a picture."""

from struct import pack
from pdfwriter import document, render, stream

SIDE, CELL, SIZE = 240, 24, 20  # of the page, of a cell in it, and of the letters
BITS = 12


def boxes(number):
    """A bar below the line, and above it a square for each bit that is set."""
    found = [(0, -200, 950, 100)]
    for bit in range(BITS):
        if number >> bit & 1:
            found.append((bit % 4 * 250, bit // 4 * 250, 200, 200))
    return found


def shorts(*values):
    return pack(f">{len(values)}H", *(v & 65535 for v in values))


# ---- TrueType
def outline(number):
    """The glyph as it is in the table "glyf"."""
    points = [p for x, y, w, h in boxes(number) for p in ((x, y), (x + w, y), (x + w, y + h), (x, y + h))]
    count = len(points) // 4
    out = shorts(count, 0, -200, 1000, 1000, *(4 * i + 3 for i in range(count)), 0) + bytes([1] * len(points))
    for axis in (0, 1):
        before = 0
        for p in points:
            out += shorts(p[axis] - before)
            before = p[axis]
    return out + bytes(-len(out) % 4)


def chart(kind, glyphs):
    """A map of the table "cmap" in one of its formats. glyphs: {character: number}"""
    first, last = min(glyphs), max(glyphs)
    row = [glyphs.get(c, 0) for c in range(first, last + 1)]
    groups = b"".join(pack(">3I", c, c, g) for c, g in sorted(glyphs.items()))
    if kind == 0:
        return shorts(0, 262, 0) + bytes(glyphs.get(c, 0) for c in range(256))
    if kind == 2:
        high = sorted({c >> 8 for c in glyphs if c > 255})
        rows = [shorts(*(glyphs.get(256 * h + c, 0) for c in range(256))) for h in [0, *high]]
        heads = [shorts(0, 256, 0, 8 * (len(rows) - i) - 6 + 512 * i) for i in range(len(rows))]
        keys = shorts(*(8 * (high.index(c) + 1) if c in high else 0 for c in range(256)))
        body = keys + b"".join(heads + rows)
        return shorts(2, len(body) + 6, 0) + body
    if kind == 4:
        found = [(c, g) for c, g in sorted(glyphs.items()) if c < 65535] + [(65535, 0)]
        n = len(found)
        ends = shorts(*(c for c, _ in found))
        body = shorts(2 * n, 0, 0, 0) + ends + shorts(0) + ends + shorts(*(g - c for c, g in found)) + bytes(2 * n)
        return shorts(4, len(body) + 6, 0) + body
    if kind == 6:
        return shorts(6, 10 + 2 * len(row), 0, first, len(row), *row)
    if kind == 10:
        return shorts(10, 0) + pack(">4I", 20 + 2 * len(row), 0, first, len(row)) + shorts(*row)
    wide = bytes(8192) if kind == 8 else b""  # which halves begin a character of four bytes
    size = 16 + len(wide) + len(groups)
    return shorts(kind, 0) + pack(">2I", size, 0) + wide + pack(">I", len(glyphs)) + groups


def sfnt(tables, kind=0x10000):
    font, body = pack(">I4H", kind, len(tables), 0, 0, 0), b""
    for tag, data in sorted(tables.items()):
        font += tag.encode() + pack(">3I", 0, 12 + 16 * len(tables) + len(body), len(data))
        body += data + bytes(-len(data) % 4)
    return font + body


def truetype(count, maps=(), names=None, more=None, kind=0x10000):
    """maps: (platform, encoding, map). names: of all glyphs, for the table "post". more: further tables"""
    glyphs = [outline(i) for i in range(count)]
    places = [sum(map(len, glyphs[:i])) for i in range(count + 1)]
    tables = {
        "glyf": b"".join(glyphs),
        "head": pack(">4I2H2Q", 0x10000, 0, 0, 0x5F0F3CF5, 0, 1000, 0, 0) + shorts(0, 0, 1000, 1000, 0, 8, 2, 1, 0),
        "hhea": pack(">I", 0x10000) + shorts(1000, 0, 0) + bytes(24) + shorts(1),
        "hmtx": shorts(1000, 0) + bytes(2 * count),
        "loca": pack(f">{count + 1}I", *places),
        "maxp": pack(">IH", 0x10000, count) + bytes(26),
    }
    if maps:
        at = 4 + 8 * len(maps)
        tables["cmap"] = shorts(0, len(maps))
        for i, (platform, encoding, _) in enumerate(maps):
            tables["cmap"] += shorts(platform, encoding) + pack(">I", at + sum(len(m[2]) for m in maps[:i]))
        tables["cmap"] += b"".join(m[2] for m in maps)
    if names:
        tables["post"] = pack(">I", 0x20000) + bytes(28) + shorts(count, *range(258, 258 + count))
        tables["post"] += b"".join(bytes([len(n)]) + n.encode() for n in names)
    tables.update(more or {})
    return sfnt(tables, kind)


# ---- Charstrings
def number(v):
    if -107 <= v <= 107:
        return bytes([v + 139])
    v += 108 if v < 0 else -108
    return bytes([(251 if v < 0 else 247) + (abs(v) >> 8), abs(v) & 255])


def words(*values):
    return b"".join(v if isinstance(v, bytes) else number(v) for v in values)


def real(v):
    digits = f"{v:g}".replace(".", "a").replace("-", "e") + "f"
    return b"\x1e" + bytes.fromhex(digits + "f" * (len(digits) % 2))


USUAL = (0.001, 0, 0, 0.001, 0, 0)


def strokes(count, close=b"", matrix=USUAL):
    """The boxes of a glyph in the operators that Type 1 and Type 2 share: rmoveto, hlineto and vlineto.
    Drawn with a matrix that stretches and shifts, they look like all others."""
    out, at = b"", (0, 0)
    across, _, _, up, *shift = matrix
    for x, y, w, h in boxes(count):
        x, y = round((x / 1000 - shift[0]) / across), round((y / 1000 - shift[1]) / up)
        w, h = round(w / 1000 / across), round(h / 1000 / up)
        out += words(x - at[0], y - at[1], b"\x15", w, b"\6", h, b"\7", -w, b"\6") + close
        at = (x, y + h)
    return out


def index(items):
    places = [1 + sum(map(len, items[:i])) for i in range(len(items) + 1)]
    return shorts(len(items)) + (b"\4" + pack(f">{len(places)}I", *places) + b"".join(items) if items else b"")


def compact(count, names=(), characters=(), codes=(), matrix=USUAL):
    """Adobe Technical Note 5176. names or characters: of all glyphs but the first. codes: of these, if not the standard ones.
    matrix: of the part of a font with characters"""
    long = lambda v: b"\x1d" + pack(">I", v)
    glyphs = index([strokes(i, matrix=matrix) + b"\x0e" for i in range(count)])
    strings = index([n.encode() for n in names] or [b"Adobe", b"Identity"]) + index([])
    charset = b"\0" + shorts(*(characters or range(391, 391 + len(names))))
    encoding = bytes([0, len(codes), *codes]) if codes else b""
    private = words(1000, b"\x14")
    head = b"\1\0\4\4" + index([b"F"])

    def parts(at):
        """What follows the head, given the places of all parts."""
        where = (b"" if matrix == USUAL else b"".join(map(real, matrix)) + b"\x0c\x07") + number(len(private)) + long(at[4]) + b"\x12"
        top = words(391, 392, 0, b"\x0c\x1e") if characters else b""
        top += long(at[1]) + b"\x0f" + (long(at[2]) + b"\x10" if codes else b"") + long(at[3]) + b"\x11"
        top += long(at[5]) + b"\x0c\x24" + long(at[6]) + b"\x0c\x25" if characters else where
        return [index([top]) + strings, charset, encoding, glyphs, private, index([where]), bytes(1 + count)]

    sizes = [len(p) for p in parts([0] * 7)]
    return head + b"".join(parts([len(head) + sum(sizes[:i]) for i in range(7)]))


def cipher(data, key):
    out = bytearray()
    for b in data:
        out.append((b ^ key >> 8) & 255)
        key = (out[-1] + key) * 52845 + 22719 & 65535
    return bytes(out)


def type1(names, encoding="StandardEncoding def", matrix=USUAL):
    """Adobe Type 1 Font Format. names: of all glyphs but the first"""
    secret = b"dup /Private 8 dict dup begin /RD {string currentfile exch readstring pop} def /ND {def} def /lenIV 4 def\n"
    secret += b"2 index /CharStrings %d dict dup begin\n" % (1 + len(names))
    for i, name in enumerate([".notdef", *names]):
        code = cipher(bytes(4) + words(0, 1000, b"\x0d") + strokes(i, b"\t", matrix) + b"\x0e", 4330)
        secret += b"/%s %d RD %s ND\n" % (name.encode(), len(code), code)
    secret += b"end end readonly put put dup /FontName get exch definefont pop mark currentfile closefile\n"
    clear = "%!PS-AdobeFont-1.0: F\n9 dict dup begin /FontName /F def /PaintType 0 def /FontType 1 def\n"
    clear += f"/FontMatrix [{' '.join(map(str, matrix))}] def /FontBBox {{0 -200 1000 1000}} def\n"
    clear += f"/Encoding {encoding}\ncurrentdict end currentfile eexec\n"
    return clear.encode() + cipher(b"\x80aaa" + secret, 55665) + b"\n" + b"0" * 512 + b"\ncleartomark\n"


# ---- Fonts of a document, whose objects begin with number 4
def simple(program, encoding="", flags=32, key="FontFile2", more="", widths="/FirstChar 0 /LastChar 255 /Widths [" + "1000 " * 256 + "]"):
    kind = {"FontFile2": "TrueType"}.get(key, "Type1")
    return [
        f"<< /Type /Font /Subtype /{kind} /BaseFont /F /FontDescriptor 5 0 R {encoding} {widths} >>",
        f"<< /Type /FontDescriptor /FontName /F /Flags {flags} /{key} 6 0 R >>",
        stream(program, more),
    ]


def composite(program, kind=2, encoding="/Identity-H", key="FontFile2", more="", extra="", others=()):
    """others: objects from number 8 on. more: of the program. extra: of the CIDFont"""
    return [
        f"<< /Type /Font /Subtype /Type0 /BaseFont /F /Encoding {encoding} /DescendantFonts [7 0 R] >>",
        f"<< /Type /FontDescriptor /FontName /F /Flags 4 /{key} 6 0 R >>",
        stream(program, more),
        f"<< /Type /Font /Subtype /CIDFontType{kind} /BaseFont /F /DW 1000 /FontDescriptor 5 0 R "
        f"/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> {extra} >>",
        *others,
    ]


# ---- Pictures
def place(cell):
    return cell % (SIDE // CELL) * CELL + 2, cell // (SIDE // CELL) * CELL + 18


def shown(directory, binary, objects, codes, before=""):
    """Draw each code, bytes or a string as it is written, in a cell of its own, behind some operators. Return the numbers that the
    glyphs say, None for an empty cell and -1 for a glyph without a number, or None if there is no picture."""
    text = [f"{before} BT /F {SIZE} Tf"]
    for i, code in enumerate(codes):
        x, y = place(i)
        text.append(f"1 0 0 1 {x} {SIDE - y} Tm {code if isinstance(code, str) else f'<{code.hex()}>'} Tj")
    pdf = document(" ".join([*text, "ET"]), objects, "/Font << /F 4 0 R >>", size=(SIDE, SIDE))
    drawn = render(directory, binary, pdf, SIDE)
    return drawn and [read(drawn[2], *place(i)) for i in range(len(codes))]


def read(pixels, x, y):
    dark = lambda i, j: pixels[3 * (SIDE * j + i)] < 128
    if not any(dark(i, j) for j in range(y - 17, y + 5) for i in range(x, x + SIZE)):
        return None
    if not all(dark(x + i, y + 3) for i in (1, 9, 17)):
        return -1
    return sum(dark(x + 5 * (bit % 4) + 2, y - 5 * (bit // 4) - 2) << bit for bit in range(BITS))
