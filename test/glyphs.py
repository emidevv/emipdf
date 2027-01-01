#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which glyph does a code show? Each says its own number.

ISO 32000-1, 9.6.6 and 9.7.4 to 9.7.6, for programs in all formats."""

from fontwriter import *
import sys
import tempfile

FAILED = []


def check(title, objects, codes, numbers, before=""):
    codes = [bytes([c]) if isinstance(c, int) else c for c in codes]
    found = shown(directory, sys.argv[1], objects, codes, before)
    if found != numbers:
        FAILED.append(title)
        print(f"{title}: {found} instead of {numbers}")


def differences(names, first=1, base=""):
    return f"/Encoding << {base} /Differences [{first} {' '.join('/' + n for n in names)}] >>"


def maps_of_characters():
    """Every format of a map, and every way to say a character."""
    glyphs = {0x41: 1, 0x42: 2, 0xE9: 3, 0x4E2D: 4, 0x20AC: 5}
    names = differences(["A", "uni0042", "eacute", "uni4E2D", "u20AC", "Euro", "B.alt", "nobody"])
    for kind in (0, 2, 4, 6, 8, 10, 12, 13):
        known = {c: g for c, g in glyphs.items() if kind or c < 256}
        want = [known.get(c, 0) for c in (0x41, 0x42, 0xE9, 0x4E2D, 0x20AC, 0x20AC)]
        for place in ((3, 1), (3, 10), (0, 3)):
            font = truetype(8, [(*place, chart(kind, known))])
            check(f"format {kind} for {place}", simple(font, names), range(1, 7), want)
    font = truetype(8, [(3, 10, chart(12, {0x1F600: 6, 0x41: 1}))])
    check("beyond 65535", simple(font, differences(["u1F600", "A"])), [1, 2], [6, 1])
    # Codes of the Macintosh: A, eacute, notequal, and Euro in the place of the currency sign
    font = truetype(8, [(1, 0, chart(0, {0x41: 1, 0x8E: 2, 0xAD: 3, 0xDB: 4}))])
    check("map of the Macintosh", simple(font, differences(["A", "eacute", "notequal", "Euro"])), range(1, 5), [1, 2, 3, 4])
    check("MacRomanEncoding", simple(font, "/Encoding /MacRomanEncoding"), [0x41, 0x8E, 0xAD, 0xDB], [1, 2, 3, 4])
    for first in (0xF000, 0xF100, 0):
        font = truetype(8, [(3, 0, chart(4, {first + 0x41: 1, first + 0xE9: 2}))])
        check(f"symbols from {first:x}", simple(font, flags=4), [0x41, 0xE9, 0x42], [1, 2, 0])
    check("no map", simple(truetype(8), flags=4), [1, 7, 8], [1, 7, 0])
    # One of its groups ends before it begins, so there are only the names.
    broken = pack(">2H7I", 12, 0, 40, 0, 2, 0, 0xFFFFFFFF, 1, 9) + pack(">2I", 5, 3)
    font = truetype(4, [(3, 10, broken)], [".notdef", "B", "A", "C"])
    check("a broken map", simple(font, differences(["A", "B", "C"])), [1, 2, 3], [2, 1, 3])


def names_of_glyphs():
    names = ["A", "one.two", "odd name", "eacute", "x" * 60]
    wanted = differences(["A", "one.two", "odd#20name", "eacute", "x" * 60, "missing"])
    font = truetype(6, [(1, 0, chart(0, {0x7F: 5}))], [".notdef", *names])
    check("names of TrueType glyphs", simple(font, wanted), range(1, 6), [1, 2, 3, 4, 5])
    # Groups for all characters, and one that ends before it starts
    odd = [shorts(kind, 0) + pack(">9I", 40, 0, 2, 0, 0xFFFFFFFF, 1, 9, 5, 0) for kind in (12, 13)]
    font = truetype(6, [(0, 4, odd[0]), (3, 10, odd[1])], [".notdef", *names])
    check("names instead of a map without order", simple(font, wanted), range(1, 6), [1, 2, 3, 4, 5])
    font = compact(6, names)
    check("names of compact glyphs", simple(font, wanted, key="FontFile3", more="/Subtype /Type1C"), range(1, 7), [1, 2, 3, 4, 5, 0])
    font = type1([n.replace(" ", "_") for n in names])
    wanted = wanted.replace("#20", "_")
    check("names of Type 1 glyphs", simple(font, wanted, key="FontFile"), range(1, 7), [1, 2, 3, 4, 5, 0])


def encodings():
    font = truetype(8, [(3, 1, chart(4, {0x41: 1, 0x2019: 2, 0x27: 3}))])
    check("StandardEncoding for text", simple(font, "/Encoding << >>"), [0x41, 0x27], [1, 2])
    check("its own codes for symbols", simple(font, flags=4), [0x41, 0x27], [1, 3])
    font = truetype(8, [(3, 1, chart(4, {0x41: 1, 0x42: 2, 0x43: 3}))])
    odd = "/Encoding << /Differences [/A 65.7 /B (x) /C 300 /A null 1 /A -1 /B 2.0 /C] >>"
    check("odd values in /Differences", simple(font, odd), [0, 65, 66, 1, 2], [1, 2, 3, 1, 3])
    # The space is missing in the font, which shows a box for it.
    check("missing characters", simple(font, "/Encoding /WinAnsiEncoding"), [0x20, 0x41, 0x7A], [0, 1, 0])
    names = ["A", "B", "C"]
    font = type1(names, "256 array 0 1 255 {1 index exch /.notdef put} for dup 8#101 /B put dup 16#42 /C put dup 67 /A put readonly def")
    check("encoding of a Type 1 program", simple(font, flags=4, key="FontFile"), [65, 66, 67, 68], [2, 3, 1, 0])
    enc = differences([".notdef", "B"], 65)
    check("explicit .notdef in Type 1", simple(font, enc, flags=4, key="FontFile"), [65, 66, 67], [0, 2, 1])
    font = compact(4, names, codes=[70, 71, 72])
    check("encoding of a compact font", simple(font, flags=4, key="FontFile3", more="/Subtype /Type1C"), [70, 71, 72, 73], [1, 2, 3, 0])
    enc = differences(["#2Enotdef", "C"], 70)
    changed = simple(font, enc, flags=4, key="FontFile3", more="/Subtype /Type1C")
    check("escaped .notdef in a compact font", changed, [70, 71, 72], [0, 3, 3])
    font = truetype(4, [(3, 1, chart(4, {65: 1, 66: 2, 0xFFFD: 3}))])
    enc = differences([".notdef", "B"], 65)
    check(".notdef is distinct from U+FFFD", simple(font, enc), [65, 66], [0, 2])
    font = truetype(4, [(3, 0, chart(4, {0xF041: 1, 0xF042: 2}))])
    check("a symbol map uses codes", simple(font, enc, flags=4), [65, 66], [1, 2])


def missing_widths():
    # An unembedded font may give an advance or leave the width to the reader.
    for family in ("Times-Roman", "Helvetica", "Symbol", "ZapfDingbats"):
        def draw(text, more=""):
            face = f"<< /Type /Font /Subtype /Type1 /BaseFont /{family} {more} >>"
            code = f"BT /F 48 Tf 8 24 Td {text} TJ ET"
            return render(directory, sys.argv[1], document(code, [face], "/Font << /F 4 0 R >>"), 192)
        enc = differences([".notdef"], 97)
        fixed = enc + " /FirstChar 97 /LastChar 98 /Widths [900 900]"
        spaced, moved = draw("[( b)]"), draw("[-900 (b)]")
        assert spaced and spaced != moved and draw("[(ab)]", enc) == spaced, family
        assert moved and draw("[(ab)]", fixed) == moved, family


def characters():
    """Of composite fonts"""
    pairs = lambda *v: [pack(">H", c) for c in v]
    long = {"key": "FontFile3", "more": "/Subtype /OpenType"}
    bare = {"key": "FontFile3", "more": "/Subtype /CIDFontType0C"}
    other = stream(shorts(0, 3, 2, 1))
    check("glyphs by number", composite(truetype(5)), pairs(1, 4, 5, 65535), [1, 4, None, None])
    check("map to glyphs, too short", composite(truetype(5), extra="/CIDToGIDMap 8 0 R", others=[other]), pairs(1, 2, 3, 4), [3, 2, 1, 0])
    font = truetype(5)
    at = font.index(b"loca") + 12
    check("a table longer than it says", composite(font[:at] + pack(">I", 8) + font[at + 4 :]), pairs(1, 2, 4), [1, 2, 4])
    check("map that cannot be read", composite(truetype(5), extra="/CIDToGIDMap /Other"), pairs(1, 2), [1, 2])
    keyed = compact(4, characters=[7, 300, 40000])
    check("characters of a compact font", composite(keyed, 0, **bare), pairs(7, 300, 40000), [1, 2, 3])
    check("they go before a map", composite(keyed, 0, extra="/CIDToGIDMap 8 0 R", others=[other], **bare), pairs(7, 300), [1, 2])
    wrapped = truetype(4, more={"CFF ": keyed}, kind=0x4F54544F)
    check("characters in OpenType", composite(wrapped, 0, **long), pairs(7, 300, 40000), [1, 2, 3])
    check("glyphs in OpenType", composite(wrapped, 2, **long), pairs(1, 2, 3), [1, 2, 3])
    plain = truetype(4, more={"CFF ": compact(4, ["a", "b", "c"])}, kind=0x4F54544F)
    check("map for a compact font", composite(plain, 0, extra="/CIDToGIDMap 8 0 R", others=[other], **long), pairs(1, 2, 3), [3, 2, 1])


def matrices():
    """Fonts that are stretched and shifted by /FontMatrix"""
    odd = (0.002, 0, 0, 0.0005, 0.1, -0.1)
    names, wanted = ["A", "B", "C"], differences(["C", "A"])
    check("matrix of a Type 1 font", simple(type1(names, matrix=odd), wanted, key="FontFile"), [1, 2], [3, 1])
    check("of a compact font", simple(compact(4, names, matrix=odd), wanted, key="FontFile3", more="/Subtype /Type1C"), [1, 2], [3, 1])
    keyed = composite(compact(4, characters=[1, 2, 3], matrix=odd), 0, key="FontFile3", more="/Subtype /CIDFontType0C")
    check("of a part of one", keyed, [b"\0\3", b"\0\1"], [3, 1])


def procedures():
    """Type 3 fonts that leave out what they should have"""
    draw = lambda i, first: stream(first + " ".join("%d %d %d %d re" % b for b in boxes(i)) + " f")
    base = "/Type /Font /Subtype /Type3 /FontBBox [0 0 0 0] /FontMatrix [.001 0 0 .001 0 0] /CharProcs << /A 5 0 R /B 6 0 R >>"
    widths = "/FirstChar 65 /LastChar 66 /Widths [1000 1000]"
    glyphs = [draw(1, "1000 0 d0 "), draw(2, "1000 0 0 0 1000 1000 d1 ")]
    names = "/Encoding << /Differences [65 /A /B] >>"
    check("Type 3", [f"<< {base} {names} {widths} >>", *glyphs], [65, 66], [1, 2])
    check("no encoding", [f"<< {base} {widths} >>", *glyphs], [65, 66], [1, 2])
    check("a name as encoding", [f"<< {base} /Encoding /WinAnsiEncoding {widths} >>", *glyphs], [65, 66], [1, 2])
    check("no widths", [f"<< {base} {names} >>", *glyphs], [65, 66], [1, 2])
    check("no width in the glyph", [f"<< {base} {names} {widths} >>", draw(1, ""), draw(2, "")], [65, 66], [1, 2])
    # 9.6.5: they begin with the pen of the page. Each square is a short thick line, of which this dash leaves the beginning.
    line = lambda i: stream("1000 0 d0 " + " ".join(f"{x} {y + h / 2} m {x + w} {y + h / 2} l S" for x, y, w, h in boxes(i)[1:]) + " 0 -200 950 100 re f")
    lines = [f"<< {base} {names} {widths} >>", line(1), line(2)]
    check("lines in glyphs", lines, [65, 66], [1, 2], "200 w")
    check("dashes in glyphs", lines, [65, 66], [0, 0], "200 w [20 1000] 0 d")
    itself = stream("1000 0 d0 " + " ".join("%d %d %d %d re" % b for b in boxes(1)) + " f BT /F 100 Tf 0 0 Td (AB) Tj ET")
    check("a glyph in itself", [f"<< {base} {names} {widths} /Resources << /Font << /F 4 0 R >> >> >>", itself, draw(2, "1000 0 d0 ")], [65, 66], [1, 2])


def strings():
    font = simple(truetype(128), flags=4)
    written = ["(A)", "<41>", "<4>", "< 4\n1 >", "<4x1>", "<>", "()", "(\\101)", "(\\7)", "(\\\n\\t)", "(\r\n)", "(\\()", "(\\A)"]
    written.append("(" + "(" * 1000 + ")" * 1000 + ")")
    check("strings", font, written, [0x41, 0x41, 0x40, 0x41, 0x41, None, None, 0x41, 7, 9, 10, 0x28, 0x41, 0x28])


def each_font(title, keys, uses):
    """Fonts that share a program, each with an encoding of its own. keys: their names in the resources. uses: the same in the text"""
    names, widths = "abcd", "/FirstChar 1 /LastChar 1 /Widths [1000]"
    font, *rest = simple(compact(5, names), "?", key="FontFile3", more="/Subtype /Type1C", widths=widths)
    first, *more = [font.replace("?", differences([names[i % 4]])) for i in range(len(keys))]
    listed = "<< " + " ".join(f"/{key} {6 + i if i else 4} 0 R" for i, key in enumerate(keys)) + " >>"
    objects = [first, *rest, *more, listed.encode("latin-1")]
    cells = min((SIDE // CELL) ** 2, len(keys))
    text = ["BT"]
    for i, key in enumerate(uses):
        x, y = place(i % cells)
        text.append(f"/{key} {SIZE} Tf 1 0 0 1 {x} {SIDE - y} Tm <01> Tj")
    contents = " ".join([*text, "ET"]).encode("latin-1")
    drawn = render(directory, sys.argv[1], document(contents, objects, f"/Font {3 + len(objects)} 0 R", (SIDE, SIDE)), SIDE)
    if not drawn or [read(drawn[2], *place(i)) for i in range(cells)] != [i % 4 + 1 for i in range(cells)]:
        FAILED.append(title)
        print(f"{title}: wrong")


def names_of_fonts():
    """Both forms of an accent, a zero and any length: a name is its bytes, in whatever way they are written."""
    keys = [b"\xc3\xa9", b"e\xcc\x81", b"AB", b"F\0", b"F", b"x" * 5000, b"x" * 4999 + b"y"]
    plain = [key.decode("latin-1").replace("\0", "#00") for key in keys]
    escaped = ["".join(f"#{c:02x}" for c in key) for key in keys]
    each_font("names of fonts", plain, escaped)
    each_font("escaped names of fonts", escaped, plain)


def many():
    keys = [f"F{i}" for i in range(5000)]
    each_font("5000 fonts", keys, keys)


with tempfile.TemporaryDirectory() as directory:
    for test in (maps_of_characters, names_of_glyphs, encodings, missing_widths, characters, matrices, procedures, strings, names_of_fonts, many):
        test()
if FAILED:
    sys.exit(f"{len(FAILED)} ways to choose a glyph went wrong")
print("Glyphs: every code shows the right one")
