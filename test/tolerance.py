#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""What viewers pass over must leave the picture as it is, and unusual ways to
say a thing must give the picture of the usual one. The rest is refused."""

from damaged import objects, write
from pdfwriter import document, render, stream
import base64
import struct
import itertools
import sys
import tempfile
import zlib

BLOCK = "0 0 1 rg 5 5 40 30 re f "
AFTER = "1 0 0 rg 50 40 40 30 re f"
FONT = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
WORDS = "BT /F 20 Tf 8 30 Td "
FORM = "/Type /XObject /Subtype /Form /BBox [0 0 96 80] "
RAMP = (
    "<< /ShadingType 2 /ColorSpace /DeviceGray /Coords [0 0 96 0] /Extend [true true] "
    "/Function << /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [1] /N 1 >> >>"
)
MARKS = "10 w 1 0 0 RG 0 0 1 rg 20 20 50 40 re B q 30 0 0 30 50 40 cm /I Do Q 2 w 5 5 m 90 9 l S "
SAMPLES = stream(
    bytes(range(0, 252, 7)), "/Subtype /Image /Width 6 /Height 6 /BitsPerComponent 8 /ColorSpace /DeviceGray"
)
PICTURE = "/Resources << /XObject << /I 5 0 R >> >>"
INK = "%.7f 0 0 .37 k 5 5 40 30 re f %.7f 0 0 .92 k 50 40 40 30 re f"
ROUND = "80 40 m 80 60 16 60 16 40 c 16 20 80 20 80 40 c W n "
INKED, INKS = "/C cs .1 .9 .4 .2 sc 50 40 40 30 re f", "/ColorSpace << /C [/ICCBased %d 0 R] >>"
HALF = "/ExtGState << /G << /ca .5 /CA .5 >> >>"
LINEAR = "[/CalRGB << /WhitePoint [.95 1 1.09] /Gamma [1 1 1] >>]"
# Outlines that marks of one shape share, if the same thread prepares them. The bend is above the page at first.
REMOTE, LINE = "9876543210 3 m " * 4, "12 10 m 60 50 l 64 20 l S "
BEND = (
    "10 70 m 30 72 l 1048 1140 m 1048 1692.3 600.3 2140 48 2140 c -504.3 2140 -952 1692.3 -952 1140 c "
    "-952 587.7 -504.3 140 48 140 c 600.3 140 1048 587.7 1048 1140 c S "
)
INTO_SIGHT = " 1 0 0 1 0 -60 cm "
# Marks of every kind, and what gives them no ink.
UNSEEN = "3 w 2 2 80 60 re B 0 0 m 90 80 l S BT /F 30 Tf 2 Tr 8 30 Td (Word) Tj ET q 40 0 0 40 9 9 cm /I Do Q "
THIN = "8 20.2 80 .3 re f 20.4 5 .3 60 re f 30 40.4 9 .5 re f 50.1 50.3 .4 .3 re f"
STENCIL = stream(b"\xaa\x55", "/Subtype /Image /ImageMask true /Width 8 /Height 2 /BitsPerComponent 1")
MIX = stream("{ mul }", "/FunctionType 4 /Domain [0 1 0 1] /Range [0 1]")
NAMES = (
    f"/Font << /F {FONT} >> /XObject << /I 4 0 R >> "
    "/ColorSpace << /None [/Separation /None /DeviceGray << /FunctionType 2 /Domain [0 1] /N 1 >>] "
    "/Nothing [/DeviceN [/None /None] /DeviceGray 5 0 R] >>"
)
# Mistakes in contents, and what viewers make of them.
MANY = "%s rg %s %d %d 1 1 re f"
TRIANGLE = "50 40 m 90 40 l 90 70 l h f"
MISTAKES = {
    "words that mean nothing": (BLOCK + "1 (a) foo what endobj null 5 0 R ] >> ) } <zz> EI " * 300 + AFTER, BLOCK + AFTER),
    "names of nothing": (BLOCK + "/N cs /N CS 5 cs /N gs 5 gs /N Do 5 Do /N sh " * 300 + AFTER, BLOCK + AFTER),
    "more operands than are needed": (
        "9 1 0 0 1 2 3 cm 0 .5 g 7 1 w 5 0 0 1 rg 1 5 5 40 30 re 4 f 9 0 1 1 0 k 3 " + TRIANGLE.replace(" l ", " l 7 "),
        "1 0 0 1 2 3 cm .5 g 1 w 0 0 1 rg 5 5 40 30 re f 0 1 1 0 k " + TRIANGLE,
    ),
    "more operands in thousands of marks": tuple(
        " ".join(MANY % (f"{a}{i % 5 / 4} {i % 7 / 6:.3f} 0", b, i % 90, i // 90 * 2) for i in range(3600))
        for a, b in (("1 ", "7 8"), ("", ""))
    ),
    "too few numbers for a colour": (
        "/DeviceRGB cs 0 0 1 sc 1 sc sc 5 5 40 30 re f /DeviceCMYK cs 0 1 1 0 sc 1 1 1 scn " + TRIANGLE,
        "0 0 1 rg 5 5 40 30 re f 0 1 1 0 k " + TRIANGLE,
    ),
    "a pattern that is not there": ("/Pattern cs /N scn 5 5 40 30 re f 1 0 0 rg " + TRIANGLE, "1 0 0 rg " + TRIANGLE),
    "a clip without a path": ("W n W* n " + BLOCK + "W n " + AFTER, BLOCK + AFTER),
    "two rules for a clip": ("5 5 80 70 re 20 20 40 40 re W W* n " + BLOCK, "5 5 80 70 re 20 20 40 40 re W* n " + BLOCK),
    "signs without a number": ("0 0 1 rg - 5 5 40 30 re f 1 - -- rg " + TRIANGLE, "0 0 1 rg 5 5 40 30 re f 1 0 0 rg " + TRIANGLE),
    "numbers with two points": ("0 0 1 rg 9.5.5 5 40 30 re f", "0 0 1 rg .5 5 40 30 re f"),
    "a string without an end": (BLOCK + AFTER + " (abc Tj", BLOCK + AFTER),
    "an array without an end": (BLOCK + AFTER + " [1 2 0 0 96 80 re f", BLOCK + AFTER),
    "many beginnings of a path": (BLOCK + "1 0 0 rg " + "7 7 m 9 9 m " * 99 + TRIANGLE, BLOCK + "1 0 0 rg " + TRIANGLE),
    "corners far away": (f"5 5 m 45 5 l 45 1{'0' * 20} l 5 1{'0' * 20} l f", "5 5 40 100 re f"),
}
# Pictures, shadings and a cell in a space, which are seen if it has an ink.
MARKS_IN = "q 40 0 0 40 3 9 cm /I Do Q q 40 0 0 40 50 9 cm /P Do Q q 5 60 40 9 re W n /S sh Q " + (
    "/Pattern cs /SP scn 50 60 40 9 re f /UC cs 1 /U scn 5 71 80 1 re f 0 g "
)


def inked(name, code=MARKS_IN):
    space = f"[/Separation /{name} /DeviceRGB << /FunctionType 2 /Domain [0 1] /C0 [1 1 1] /C1 [.2 .4 .6] /N 1 >>]"
    one = "<< /FunctionType 2 /Domain [0 1] /C0 [1] /C1 [1] /N 1 >>"
    shading = f"<< /ShadingType 2 /ColorSpace {space} /Coords [0 0 90 0] /Extend [true true] /Function {one} >>"
    picture = "/Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 /ColorSpace "
    return document(
        BLOCK + code + AFTER,
        [
            stream(b"\xff", picture + space),
            stream(b"\0", picture + f"[/Indexed {space} 0 <ff>]"),
            stream("0 0 9 9 re f", "/PatternType 1 /PaintType 2 /TilingType 1 /BBox [0 0 9 9] /XStep 9 /YStep 9"),
        ],
        f"/XObject << /I 4 0 R /P 5 0 R >> /Shading << /S {shading} >> /ColorSpace << /UC [/Pattern {space}] >> "
        f"/Pattern << /SP << /PatternType 2 /Shading {shading} >> /U 6 0 R >>",
    )


def stand_ins(direct):
    """Marks of every kind in the spaces of the device, for which the resources have others, or in these."""
    one = "<< /FunctionType 2 /Domain [0 1] /C0 [%s] /C1 [%s] /N 1 >>"
    spaces = {
        "Gray": ("[/Separation /Ink /DeviceRGB %s]" % (one % ("0 .2 .6", "1 .5 0")), ".25"),
        "RGB": (
            "[/CalRGB << /WhitePoint [.9505 1 1.089] /Gamma [2.2 2.2 2.2] "
            "/Matrix [.3576 .7152 .1192 .4124 .2126 .0193 .1805 .0722 .9505] >>]",
            ".8 .4 0",
        ),
        "CMYK": ("[/DeviceN [/A /B /C /D] /DeviceRGB 4 0 R]", ".1 .6 .3 .7"),
    }
    extra = [stream("{ pop 3 1 roll }", "/FunctionType 4 /Domain [0 1 0 1 0 1 0 1] /Range [0 1 0 1 0 1]")]
    body, names = [], {"ColorSpace": "", "XObject": "", "Shading": "", "Pattern": ""}
    for i, (kind, (space, color)) in enumerate(spaces.items()):
        name = kind if direct else "Device" + kind
        own = space if direct else "/" + name
        names["ColorSpace"] += f"/{'' if direct else 'Default'}{kind} {space} /U{kind} [/Pattern {own}] "
        data = bytes(round(255 * float(v)) for v in color.split())
        smooth = f"/ColorSpace {own} /Coords [0 0 99 0] /Extend [true true] /Function {one % (color, color)}"
        corner = [b"\0" + bytes([x, y]) + data for x, y in ((40, 10), (50, 10), (40, 30), (50, 30))]
        size = "/Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 /ColorSpace "
        marks = {
            "XObject": [
                stream(data, size + own),
                stream(b"\0", size + f"[/Indexed {own} 0 <{data.hex()}>]"),
                stream(f"/{name} cs {color} sc 0 0 9 9 re f", "/Subtype /Form /BBox [0 0 9 9]"),
            ],
            "Shading": [
                f"<< /ShadingType 2 {smooth} >>",
                stream(
                    b"".join(corner[j] for j in (0, 1, 2, 1, 2, 3)),
                    f"/ShadingType 4 /ColorSpace {own} /BitsPerCoordinate 8 /BitsPerComponent 8 /BitsPerFlag 8 "
                    f"/Decode [0 255 0 255 {'0 1 ' * len(data)}]",
                ),
            ],
            "Pattern": [
                f"<< /PatternType 2 /Shading << /ShadingType 2 {smooth} >> >>",
                stream("0 0 9 9 re f", "/PatternType 1 /PaintType 2 /TilingType 1 /BBox [0 0 9 9] /XStep 9 /YStep 9"),
            ],
        }
        for key, values in marks.items():
            for j, value in enumerate(values):
                extra.append(value)
                names[key] += f"/{kind}{j} {len(extra) + 3} 0 R "
        fill = {"Gray": "g", "RGB": "rg", "CMYK": "k"}[kind]
        body.append(
            f"q 1 0 0 1 0 {23 * i} cm "
            + (f"/{kind} cs {color} scn" if direct else f"{color} {fill}")
            + " 0 0 9 9 re f "
            + " ".join(f"q 9 0 0 9 {10 * j + 10} 0 cm /{kind}{j} Do Q" for j in (0, 1))
            + f" q 1 0 0 1 30 0 cm /{kind}2 Do Q q 40 0 9 9 re W n /{kind}0 sh Q "
            + f"q 9 0 0 9 50 0 cm BI /W 1 /H 1 /BPC 8 /CS /{name} /F /AHx "
            + f"ID {data.hex()}> EI Q /Pattern cs /{kind}0 scn 60 0 9 9 re f /U{kind} cs {color} /{kind}1 scn "
            + f"70 0 9 9 re f 1 0 0 1 0 0 cm /{kind}1 sh Q"
        )
    return document(" ".join(body), extra, " ".join(f"/{key} << {value}>>" for key, value in names.items()))


LAB = "/ColorSpace << /L [/Lab << /WhitePoint [.95 1 1.09] %s >>] >>"


def undyed(cell, form, square, paint=2):
    """A cell without a colour of its own, with a form and a pattern in it."""
    tiling = "/PatternType 1 /PaintType %d /TilingType 1 /BBox [0 0 40 40] /XStep %d /YStep %d "
    spaces = "/ColorSpace << /C [/Pattern /DeviceRGB] >> "
    names = "/Resources << /XObject << /X 5 0 R >> /Pattern << /Q 6 0 R >> " + spaces + ">>"
    return document(
        "/C cs 0 .4 .8 /P scn 2 3 90 70 re f",
        [stream(cell, tiling % (2, 40, 40) + names), stream(form, FORM), stream(square, tiling % (paint, 5, 5))],
        spaces + "/Pattern << /P 4 0 R >>",
    )


def undyed_glyph(form):
    """A glyph that takes the colour of the text, with a form in it."""
    return document(
        "0 .4 .8 rg BT /F 70 Tf 5 10 Td (a) Tj ET",
        [
            "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1 1] /FontMatrix [1 0 0 1 0 0] /FirstChar 97 /LastChar 97 "
            "/Widths [1] /Encoding << /Differences [97 /a] >> /CharProcs << /a 5 0 R >> "
            "/Resources << /XObject << /X 6 0 R >> >> >>",
            stream("1 0 0 0 1 1 d1 .01 0 0 .01 0 0 cm 0 0 30 50 re f /X Do"),
            stream(form, FORM),
        ],
        "/Font << /F 4 0 R >>",
    )


def damage(code):
    """Contents whose data break off behind the code, inside a comment."""
    data = bytearray(
        zlib.compress(code.encode() + b"\n%" + bytes(97 + (i * i * 7919 >> 5) % 26 for i in range(90000)), 9)
    )
    data[len(data) * 3 // 4 :] = b"\xff" * (len(data) // 4)
    return b"<< /Filter /FlateDecode /Length %d >>\nstream\n%s\nendstream" % (len(data), data)


def flushed(code):
    z = zlib.compressobj()
    data = z.compress(code.encode()) + z.flush(zlib.Z_SYNC_FLUSH)
    return b"<< /Filter /FlateDecode /Length %d >>\nstream\n%s\nendstream" % (len(data), data)


def wrapped(fields, data):
    return b"<< %s /Length %d >>\nstream\n%s\nendstream" % (fields.encode(), len(data), data)


def rows(code, columns=16):
    """Contents in rows of a predictor, the last of which is not filled up."""
    text, out, last = code.encode(), b"", bytes(columns)
    assert len(text) % columns
    for i in range(0, len(text), columns):
        row = text[i : i + columns]
        out += b"\2" + bytes((a - b) & 255 for a, b in zip(row, last))
        last = row
    return stream(out, f"/DecodeParms << /Predictor 12 /Columns {columns} >>")


def identity_lab():
    """CIELAB input to the same color on a two-node grid per component."""
    eye = [65536 * (i % 4 == 0) for i in range(9)]
    table = b"mft1" + bytes(4) + bytes([3, 3, 2, 0]) + struct.pack(">9i", *eye)
    table += bytes(range(256)) * 3
    table += b"".join(bytes(v) for v in itertools.product((0, 255), repeat=3))
    table += bytes(range(256)) * 3
    point = struct.pack(">3i", 63190, 65536, 54061)
    white = b"XYZ " + bytes(4) + point
    body = struct.pack(">I4sII4sII", 2, b"A2B0", 156, len(table), b"wtpt", 156 + len(table), len(white))
    body += table + white
    head = struct.pack(">I4xI4s4s4s12x4s", len(body) + 128, 0x02400000, b"spac", b"Lab ", b"Lab ", b"acsp")
    return head.ljust(68, b"\x00") + point + bytes(48) + body


def lab_image(wrapped, name, color):
    spec = "[/Lab << /WhitePoint [.9642 1 .8249] /Range [-128 127 -128 127] >>]"
    profile = stream(identity_lab(), "/N 3 /Alternate " + spec)
    base = "[/ICCBased 4 0 R]" if wrapped else spec
    fn = ("<< /FunctionType 2 /N 1 /Domain [0 1] /Range [0 100 -128 127 -128 127] "
          "/C0 [100 0 0] /C1 [" + " ".join(str(n) for n in color) + "] >>")
    space = f"[{name} {base} {fn}]"
    image = stream(bytes([0, 85, 170, 255]), "/Type /XObject /Subtype /Image /Width 4 /Height 1 "
                   f"/BitsPerComponent 8 /ColorSpace {space}")
    return document("q 96 0 0 80 0 0 cm /Im Do Q", [profile, image], "/XObject << /Im 5 0 R >>")


def check_lab(draw):
    for label in ("/DeviceN [/Ink]", "/Separation /Ink"):
        for color in ((60, 0, 0), (58, -20, -15), (70, 16, -16)):
            a = draw(lab_image(False, label, color))
            b = draw(lab_image(True, label, color))
            assert a and b and a[:2] == b[:2]
            dif = max(abs(x - y) for x, y in zip(a[2], b[2]))
            assert dif <= 2, (label, color, dif)


def inks_profile():
    """A profile for four inks: a table of two steps for each, to Lab."""
    levels = [max(0, 255 - 60 * bin(i >> 1).count("1") - 200 * (i & 1)) for i in range(16)]
    table = b"mft1" + bytes(4) + bytes([4, 3, 2, 0]) + struct.pack(">9i", *(65536 * (i % 4 == 0) for i in range(9)))
    table += bytes(range(256)) * 4 + b"".join(
        bytes([v, 128 + (i & 4) * 9, 128 - (i & 2) * 20]) for i, v in enumerate(levels)
    )
    table += bytes(range(256)) * 3
    white = b"XYZ " + bytes(4) + struct.pack(">3i", 63190, 65536, 54061)
    tags = [(b"A2B0", table + bytes(-len(table) % 4)), (b"wtpt", white)]
    head, body, at = struct.pack(">I", len(tags)), b"", 128 + 4 + 12 * len(tags)
    for name, data in tags:
        head += name + struct.pack(">2I", at + len(body), len(data))
        body += data
    size = 128 + len(head) + len(body)
    start = struct.pack(">I4sI4s4s4s12x4s", size, b"", 0x02400000, b"prtr", b"CMYK", b"Lab ", b"acsp")
    return start.ljust(68, b"\0") + struct.pack(">3i", 63190, 65536, 54061) + bytes(48) + head + body


def contents(pdf, record):
    """The same file with other contents, which are its last object."""
    records = objects(pdf)
    return write(records[:-1] + [(records[-1][0], record)])


def mapped_codes(work, binary):
    def draw(chars, enc, order, to_unicode="", family="Helvetica"):
        face = (
            f"<< /Type /Font /Subtype /Type0 /BaseFont /{family} /Encoding /"
            + enc
            + " /DescendantFonts [5 0 R] "
            + to_unicode
            + " >>"
        )
        child = (
            f"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /{family} /DW 1000 "
            "/CIDSystemInfo << /Registry (Adobe) /Ordering (" + order + ") /Supplement 0 >> >>"
        )
        data = document("BT /F 16 Tf 8 20 Td <" + chars + "> Tj ET", [face, child], "/Font << /F 4 0 R >>")
        return render(work, binary, data, 96)

    # Three spellings of SimSun. Adobe-GB1 supplies the character map.
    chinese = draw("4E2D65875B57", "UniGB-UCS2-H", "GB1", family="SimSun")
    assert chinese and min(chinese[2]) < 96
    for family in ("#CB#CE#CC#E5", "#E5#AE#8B#E4#BD#93"):
        assert chinese == draw("4E2D65875B57", "UniGB-UCS2-H", "GB1", family=family)

    plain = draw("00410042", "UniJIS-UCS2-H", "Japan1")
    assert plain and min(plain[2]) < 64
    assert plain == draw("004103780042", "UniJIS-UCS2-H", "Japan1")
    # Two names of Japanese Gothic in different writing systems. The
    # document supplies advances but no font program. On machines without
    # a matching sans face the built-in font still draws the characters.
    def japanese(base):
        image = draw("304230443046", "UniJIS-UCS2-H", "Japan1", family=base)
        assert image and min(image[2]) < 96, base
        return image

    normal = japanese("MS-Gothic")
    assert normal == japanese("#82l#82r#83S#83V#83b#83N")
    medium = japanese("HeiseiKakuGo-W5")
    assert medium == japanese("KozGoPro-Medium")
    bold = japanese("HiraginoSans-W6")
    assert bold == japanese("MS-Gothic,Bold")
    # If local weights are available, a bold face has more ink.
    if bold != normal:
        assert sum(bold[2]) < sum(normal[2])


    named = draw("0041", "Identity-H", "Identity", "/ToUnicode /Identity-H")
    normal = document("BT /F 16 Tf 8 20 Td (A) Tj ET", [FONT], "/Font << /F 4 0 R >>")
    assert named and named == render(work, binary, normal, 96)
    assert draw("0041", "Identity-H", "Identity") is None


if __name__ == "__main__":
    folder = tempfile.TemporaryDirectory(prefix="tolerance-")
    mapped_codes(folder.name, sys.argv[1])
    draw = lambda pdf: render(folder.name, sys.argv[1], bytes(pdf), 96)
    check_lab(draw)
    plain = document(BLOCK + AFTER)
    text = lambda code: document(code, [FONT], "/Font << /F 4 0 R >>")
    form = lambda code, fields=FORM, extra="", more=(): document(
        BLOCK + "/X Do " + AFTER, [stream(code, fields), *more], f"/XObject << /X 4 0 R >> {extra}"
    )
    state = lambda code, fields: document(code, [], f"/ExtGState << /G << {fields} >> >>")
    # A cell and a glyph that have no colours, with a form and another glyph in them.
    glyph = lambda number, more: (
        "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1 1] /FontMatrix [1 0 0 1 0 0] /FirstChar 97 /LastChar 97 "
        f"/Widths [1] /Encoding << /Differences [97 /a] >> /CharProcs << /a {number} 0 R >> /Resources << {more} >> >>"
    )
    colorless = lambda own: document(
        "/C cs 0 .4 .8 /P scn 0 0 96 40 re f .8 .4 0 rg BT /F 1 Tf 0 40 Td (a) Tj ET",
        [
            stream(
                own + "0 0 7 7 re f /X Do BT /G 9 Tf 14 1 Td (a) Tj ET",
                "/PatternType 1 /PaintType 2 /TilingType 1 /BBox [0 0 24 20] /XStep 24 /YStep 20 "
                "/Resources << /XObject << /X 5 0 R >> /Font << /G 6 0 R >> >>",
            ),
            stream(own + "8 8 7 7 re B", FORM),
            glyph(7, ""),
            stream("1 0 d0 " + own + "0 0 1 1 re f"),
            glyph(9, "/XObject << /X 5 0 R >> /Font << /G 6 0 R >>"),
            stream("96 0 0 0 96 80 d1 " + own + "30 2 9 9 re B /X Do BT /G 9 Tf 50 1 Td (a) Tj ET"),
        ],
        "/ColorSpace << /C [/Pattern /DeviceRGB] >> /Pattern << /P 4 0 R >> /Font << /F 8 0 R >>",
    )
    inner = "0 1 0 rg 20 20 50 40 re f "
    twice = inner + "1 0 0 rg 30 30 60 45 re f "
    knockout = FORM + "/Group << /S /Transparency /K true >> /Resources << /ExtGState << /G << %s >> >> >>"
    inks = "0 1 1 0 k 5 5 40 30 re f 1 0 0 0 k 50 40 40 30 re f 0 0 0 1 k 5 50 9 9 re f"
    profile, printed = stream(inks_profile(), "/N 4"), "/OutputIntents [<< /S /GTS_PDFX /DestOutputProfile 4 0 R >>] "
    catalog = lambda pdf, more: bytes(pdf).replace(b"/Type /Catalog", b"/Type /Catalog " + more.encode())
    rebuilt = lambda pdf: write(objects(pdf))
    ticks = [f"{i} 20 m {i} 24 l S" for i in range(10, 85)] + ["5 20 m 90 20 l S"]
    square = "q 90 0 0 90 0 0 cm BI /W 2 /H 2 /BPC 8 "
    same = {
        "opaque paint over a painted text clip": (
            text(WORDS + "4 Tr (Rag) Tj ET 1 0 0 rg 0 0 96 80 re f"),
            text(WORDS + "7 Tr (Rag) Tj ET 1 0 0 rg 0 0 96 80 re f"),
        ),
        "ticks followed by an axis": (document(" ".join(ticks)), document(" n ".join(ticks))),
        "unknown words": (document(BLOCK + "frob 1 2 (a) whatever /N zz " + AFTER), plain),
        "a picture in the text with a space that has a name": (
            document(square + "/CS /Mine ID abcdefghijkl EI Q", [], "/ColorSpace << /Mine /DeviceRGB >>"),
            document(square + "/CS /RGB ID abcdefghijkl EI Q"),
        ),
        **{what: (document(odd), document(usual)) for what, (odd, usual) in MISTAKES.items()},
        # Forms can take them from there, but no viewer does that for a cell.
        "names in a cell that only the page has": tuple(
            document(
                "/Pattern cs /P scn 0 0 96 80 re f",
                [
                    stream(
                        names + BLOCK,
                        "/PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 48 40] /XStep 48 /YStep 40 /Resources << >>",
                    ),
                    stream(inner, FORM),
                ],
                "/Pattern << /P 4 0 R >> /XObject << /X 5 0 R >> /ExtGState << /G << /ca 0 >> >>",
            )
            for names in ("/X Do /G gs ", "")
        ),
        "Tf without operands": (document(BLOCK + "BT Tf /F Tf ET " + AFTER), plain),
        "text before any font": (document(BLOCK + "BT (abc) Tj [(d) 9 (e)] TJ ET " + AFTER), plain),
        "an end of compatibility too many": (document("EX BX what EX EX " + BLOCK + AFTER), plain),
        "an undefined font name": (
            text(WORDS + "/Other 20 Tf (abc) Tj /F 18 Tf (fg) Tj ET"),
            document(
                WORDS + "/Other 20 Tf (abc) Tj /F 18 Tf (fg) Tj ET",
                [FONT, "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >>"],
                "/Font << /F 4 0 R /Other 5 0 R >>",
            ),
        ),
        **{
            f"a font that is {what}": (
                document(WORDS + "(abc) Tj ET " + BLOCK, [font], "/Font << /F 4 0 R >>"),
                document(WORDS + "(abc) Tj ET " + BLOCK),
            )
            for what, font in {"null": "null", "a number": "7", "empty": "<< >>", "cut short": "<< /Widths [ 1 >>"}.items()
        },
        "a name of ten thousand letters": tuple(
            document(
                WORDS + "(ABC) Tj ET " + BLOCK,
                [FONT.replace("/WinAnsiEncoding", f"<< /Differences [65 /C /{'n' * length} /A] >>")],
                "/Font << /F 4 0 R >>",
            )
            for length in (10000, 9)
        ),
        "a name with blanks": (
            document(
                WORDS + "(abc) Tj ET " + BLOCK,
                [FONT.replace("/Helvetica", "/Helvetica Neue 2")],
                "/Font << /F 4 0 R >> /Other /Name of nothing",
                options="/Title /What a page /Rotate 90",
            ),
            document(WORDS + "(abc) Tj ET " + BLOCK, [FONT], "/Font << /F 4 0 R >>", rotate=90),
        ),
        "turned by many rounds": (document(BLOCK, rotate=90000000090), document(BLOCK, rotate=90)),
        "turned back": (document(BLOCK, rotate=-450), document(BLOCK, rotate=270)),
        "a unit larger than the earth": (document(BLOCK, options=f"/UserUnit 1{'0' * 44}"), document(BLOCK)),
        "a unit smaller than an atom": (document(BLOCK, options=f"/UserUnit .{'0' * 20}1"), document(BLOCK)),
        "a colour without numbers": (document("/DeviceRGB cs sc 5 5 40 30 re f"), document("5 5 40 30 re f")),
        "points and long numbers": (document(f". . 1. rg 5.{'0' * 120} 5 40 30.{'0' * 99}1 re f " + AFTER), plain),
        "numbers with letters": (document(BLOCK + "1 2e-05 3 -inf 1 1E+2 " + AFTER), plain),
        "a mesh without any bits": (
            document(
                BLOCK + "/S sh " + AFTER,
                [
                    stream(
                        "whatever",
                        "/ShadingType 4 /ColorSpace /DeviceGray "
                        "/BitsPerFlag 0 /BitsPerCoordinate 0 /BitsPerComponent 0 /Decode [0 1 0 1 0 1]",
                    )
                ],
                "/Shading << /S 4 0 R >>",
            ),
            plain,
        ),
        "words in an array": (text(WORDS + "[(ab) 0 Tc (cd) 0 Tw (e)] TJ"), text(WORDS + "[(ab) (cd) (e)] TJ")),
        "contents with a damaged end": (contents(plain, damage(BLOCK + AFTER)), plain),
        "a string at the damaged end": (contents(plain, damage(BLOCK + AFTER + " (")), plain),
        "contents without a final block": (contents(plain, flushed(BLOCK + AFTER)), plain),
        "contents with an unfinished row": (contents(plain, rows(BLOCK + AFTER + " ")), plain),
        "bytes behind the end of hexadecimal data": (
            contents(plain, wrapped("/Filter /ASCIIHexDecode", (BLOCK + AFTER).encode().hex().encode() + b">endstr")),
            plain,
        ),
        "bytes behind the end of base 85": (
            contents(
                plain, wrapped("/Filter /ASCII85Decode", base64.a85encode((BLOCK + AFTER).encode()) + b"~>endstr")
            ),
            plain,
        ),
        "a branch of the page tree without pages": (
            rebuilt(
                document(BLOCK + AFTER, ["<< /Type /Pages /Parent 2 0 R /Count 0 /Kids [ ] >>"]).replace(
                    b"/Kids [3 0 R]", b"/Kids [4 0 R 3 0 R]"
                )
            ),
            plain,
        ),
        "a matrix that is missing": (form(inner, FORM + "/Matrix 99 0 R /Group 98 0 R"), form(inner)),
        "a box of references": (
            form(inner, "/Subtype /Form /BBox [5 0 R 5 0 R 96 6 0 R]", "", ["0", "80"]),
            form(inner),
        ),
        "a form that draws itself": (
            form(inner + "/X Do ", FORM + "/Resources << /XObject << /X 4 0 R >> >>"),
            form(inner),
        ),
        "default colours of the device": (
            document(BLOCK + AFTER, [], "/ColorSpace << /DefaultRGB /DeviceRGB /DefaultGray 99 0 R >>"),
            plain,
        ),
        "default colours that are chosen": (
            document(
                "5 5 40 30 re f .4 g " + AFTER.replace("1 0 0 rg", ""),
                ["<< /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [1 0 0] /N 1 >>"],
                "/ColorSpace << /DefaultGray [/Separation /Red /DeviceRGB 4 0 R] >>",
            ),
            document("5 5 40 30 re f " + AFTER),
        ),
        "default colours that are not used": (
            document(
                BLOCK + AFTER, [], "/ColorSpace << /DefaultGray [/CalGray << /WhitePoint [.95 1 1.09] /Gamma 3 >>] >>"
            ),
            plain,
        ),
        "a profile that is a form, too": (
            document("/X Do " + INKED, [stream(inner, FORM + "/N 4")], "/XObject << /X 4 0 R >> " + INKS % 4),
            document("/X Do " + INKED, [stream(inner, FORM), stream("none", "/N 4")], "/XObject << /X 4 0 R >> " + INKS % 5),
        ),
        "a profile that is a layer, too": (
            rebuilt(
                catalog(
                    document(
                        "/OC /L BDC " + BLOCK + "EMC " + INKED,
                        [stream("none", "/Type /OCG /N 4")],
                        "/Properties << /L 4 0 R >> " + INKS % 4,
                    ),
                    "/OCProperties << /OCGs [4 0 R] /D << >> >>",
                )
            ),
            document(BLOCK + INKED, [stream("none", "/N 4")], INKS % 4),
        ),
        "an output intent for a screen": (
            rebuilt(catalog(document(inks, [stream("any", "/N 3")]), printed)),
            document(inks),
        ),
        "an output intent for a printer": (
            rebuilt(catalog(document(inks, [profile]), printed)),
            document("/C cs /C CS " + inks.replace("k", "sc"), [profile], "/ColorSpace << /C [/ICCBased 4 0 R] >>"),
        ),
        "usual settings in a knockout group": (
            form("/G gs " + inner, knockout % "/AIS false /TK true"),
            form(inner, knockout % ""),
        ),
        "shape as opacity where all is opaque": (form("/G gs " + inner, knockout % "/AIS true"), form(inner)),
        "shape as opacity in a knockout group": (
            form("/G gs " + twice, knockout % "/AIS true /ca .5"),
            form("/G gs " + twice, (knockout % "/ca .5").replace("/K true", "")),
        ),
        "marks without opacity": (state(BLOCK + "q /G gs 0 0 96 80 re B Q " + AFTER, "/ca 0 /CA 0"), plain),
        "a blend mode in a plain form": (
            form("/G gs " + inner, FORM + "/Resources << /ExtGState << /G << /BM /Multiply >> >> >>"),
            document(
                "1 g 0 0 96 80 re f " + BLOCK + "/G gs " + inner + "/N gs " + AFTER,
                [],
                "/ExtGState << /G << /BM /Multiply >> /N << /BM /Normal >> >>",
            ),
        ),
        "a mirrored outline of text": (
            text(WORDS + "1 0 0 -1 8 50 Tm 2 w 1 Tr (Rag) Tj"),
            text("1 0 0 -1 0 80 cm " + WORDS + "2 w 1 Tr (Rag) Tj"),
        ),
        "pictures in a pattern": (
            document(
                "/Pattern cs /P scn 0 0 96 80 re f",
                [
                    stream(
                        "24 0 0 20 0 0 cm /I Do",
                        "/PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 24 20] /XStep 24 /YStep 20 " + PICTURE,
                    ),
                    SAMPLES,
                ],
                "/Pattern << /P 4 0 R >>",
            ),
            document(
                " ".join(f"q 24 0 0 20 {x * 24} {y * 20} cm /I Do Q" for y in range(4) for x in range(4)),
                [SAMPLES],
                "/XObject << /I 4 0 R >>",
            ),
        ),
        "colours where they come from outside": (colorless("1 0 0 rg 0 1 0 RG /DeviceGray cs .5 sc "), colorless("")),
        # A hatch of 9 x 3 samples, and the same as rectangles.
        "a stencil in a pattern": (
            document(
                "/C cs 0 .4 .8 /P scn 5 5 80 70 re f",
                [
                    stream(
                        "7 0 0 6 .5 .5 cm /I Do",
                        "/PatternType 1 /PaintType 2 /TilingType 1 /BBox [0 0 8 8] /XStep 8 /YStep 8 " + PICTURE,
                    ),
                    stream(
                        bytes([0x9A, 0x80, 0x9A, 0x00, 0x7F, 0x80]),
                        "/Subtype /Image /Width 9 /Height 3 /BitsPerComponent 1 /ImageMask true /Decode [1 0]",
                    ),
                ],
                "/ColorSpace << /C [/Pattern /DeviceRGB] >> /Pattern << /P 4 0 R >>",
            ),
            document(
                "/C cs 0 .4 .8 /P scn 5 5 80 70 re f",
                [
                    stream(
                        "7 0 0 6 .5 .5 cm "
                        + " ".join(
                            f"{x / 9:.6f} {1 - (y + 1) / 3:.6f} {1 / 9:.6f} {1 / 3:.6f} re"
                            for y, row in enumerate((0x9A8, 0x9A0, 0x7F8))
                            for x in range(9)
                            if row >> (11 - x) & 1
                        )
                        + " f",
                        "/PatternType 1 /PaintType 2 /TilingType 1 /BBox [0 0 8 8] /XStep 8 /YStep 8 ",
                    )
                ],
                "/ColorSpace << /C [/Pattern /DeviceRGB] >> /Pattern << /P 4 0 R >>",
            ),
        ),
        # There the colour is given from outside, and operators that set one have no effect.
        "colours in a cell without one": (
            undyed(
                "1 0 0 rg 0 0 9 9 re f /X Do /Pattern cs /Q scn 20 20 20 20 re f",
                ".5 g 0 1 0 RG 12 2 9 9 re B 3 w 0 0 1 0 K 2 30 m 18 38 l S",
                "0 0 1 rg 0 0 3 3 re f",
                1,
            ),
            undyed(
                "0 0 9 9 re f /X Do /C cs 0 .4 .8 /Q scn 20 20 20 20 re f",
                "12 2 9 9 re B 3 w 2 30 m 18 38 l S",
                "0 0 3 3 re f",
            ),
        ),
        "colours in a form behind d1": (
            undyed_glyph("1 0 0 rg 40 0 30 20 re f /Pattern cs 0 1 0 RG 5 w 40 40 m 90 70 l S"),
            undyed_glyph("40 0 30 20 re f 5 w 40 40 m 90 70 l S"),
        ),
        # The opacity of a plain form is that of each mark, but an outline
        # and its fill are one mark.
        "a translucent plain form": (
            document(
                "0 1 0 rg 0 0 50 80 re f /G gs /X Do",
                [stream(MARKS, FORM + PICTURE), SAMPLES],
                "/XObject << /X 4 0 R >> " + HALF,
            ),
            document("0 1 0 rg 0 0 50 80 re f /G gs " + MARKS, [SAMPLES, SAMPLES], "/XObject << /I 5 0 R >> " + HALF),
        ),
        "a plain form with and without opacity": (
            document(
                "/X Do /G gs .5 0 0 .5 40 30 cm /X Do",
                [stream(MARKS, FORM + PICTURE), SAMPLES],
                "/XObject << /X 4 0 R >> " + HALF,
            ),
            document(
                "/X Do /G gs .5 0 0 .5 40 30 cm /Y Do",
                [stream(MARKS, FORM + PICTURE), SAMPLES, stream(MARKS, FORM + PICTURE)],
                "/XObject << /X 4 0 R /Y 6 0 R >> " + HALF,
            ),
        ),
        "an outline fainter than its fill": (
            document(
                "/G gs /X Do",
                [stream(MARKS, FORM + PICTURE), SAMPLES],
                "/XObject << /X 4 0 R >> " + HALF.replace("/ca .5", "/ca .8"),
            ),
            document("/G gs " + MARKS, [SAMPLES], "/XObject << /I 4 0 R >> " + HALF.replace("/ca .5", "/ca .8")),
        ),
        "default colours of another kind": (
            document(BLOCK + AFTER, [], f"/ColorSpace << /DefaultRGB {LINEAR} >>"),
            document("/C cs " + (BLOCK + AFTER).replace("rg", "sc"), [], f"/ColorSpace << /C {LINEAR} >>"),
        ),
        # A rule that is a picture 0.3 pixels high, as Ghostscript writes them.
        "a picture thinner than a pixel": (
            document("q 80 0 0 .3 8 40.2 cm BI /IM true /W 1 /H 1 /BPC 1 /F /AHx ID 00> EI Q"),
            document("8 40 80 1 re f"),
        ),
        "thin marks under a mask": (
            document(
                "/G gs " + THIN,
                [stream(".5 g 0 0 96 80 re f", FORM + "/Group << /S /Transparency /CS /DeviceGray >>")],
                "/ExtGState << /G << /SMask << /S /Luminosity /G 4 0 R >> >> >>",
            ),
            document("/G gs " + THIN, [], HALF),
        ),
        "a line that begins far away": (document(REMOTE + LINE), document(LINE)),
        "pages of a branch that says it has none": (
            rebuilt(plain.replace(b"/Count 1 /Kids [3 0 R]", b"/Count 0 /Kids [3 0 R]")),
            plain,
        ),
        "a line that comes into sight": (
            document("7 w " + BEND * 40 + INTO_SIGHT + BEND * 40),
            document("7 w " + ("1 1 m " + BEND) * 40 + INTO_SIGHT + ("2 3 m " + BEND) * 40),
        ),
        "a clip that goes around its inside twice": (
            document(
                "q 10 10 m 80 15 l 45 70 l 10 10 l 80 15 l 45 70 l h W* n 0 1 0 rg 40 25 10 10 re f Q " + BLOCK + AFTER
            ),
            plain,
        ),
        "black ink alone": (document(INK % (0, 0)), document(INK % (1e-7, 1e-7))),
        "marked contents and extensions in each other": (
            document("/A BMC BX " * 5000 + BLOCK + "EX EMC " * 5000 + AFTER),
            document(BLOCK + AFTER),
        ),
        "a space of patterns before one is chosen": (
            document(BLOCK + "/Pattern cs /Pattern CS " + UNSEEN + "0 g 0 G " + AFTER, [STENCIL, MIX], NAMES),
            document(BLOCK + AFTER),
        ),
        "a space whose only ink is named None": (
            document(BLOCK + "/None cs /None CS 1 scn .5 SCN " + UNSEEN + "0 g 0 G " + AFTER, [STENCIL, MIX], NAMES),
            document(BLOCK + AFTER),
        ),
        "a space whose inks are all named None": (
            document(BLOCK + "/Nothing cs /Nothing CS 1 1 scn " + UNSEEN + "0 g 0 G " + AFTER, [STENCIL, MIX], NAMES),
            document(BLOCK + AFTER),
        ),
        "marks of every kind in a space without ink": (inked("None"), document(BLOCK + AFTER)),
        "other spaces for those of the device": (stand_ins(False), stand_ins(True)),
        "an ink named All in marks of every kind": (inked("All"), inked("Other")),
        "the ranges of Lab the wrong way round": (
            document("/L cs 60 30 -40 scn 5 5 80 60 re f", [], LAB % "/Range [90 -90 80 -80]"),
            document("/L cs 60 30 -40 scn 5 5 80 60 re f", [], LAB % "/Range [-90 90 -80 80]"),
        ),
        "a mark that is covered inside a round clip": (
            document(ROUND + "/S sh 0 0 1 rg 0 0 96 80 re f", [], f"/Shading << /S {RAMP} >>"),
            document(ROUND + "0 0 1 rg 0 0 96 80 re f"),
        ),
        # Black with the opacity of a ramp is what the ramp from white is.
        "a shading as a mask": (
            document(
                "/G gs 0 0 96 80 re f",
                [
                    stream(
                        "/S sh",
                        FORM + "/Group << /S /Transparency /CS /DeviceGray >> "
                        f"/Resources << /Shading << /S {RAMP} >> >>",
                    )
                ],
                "/ExtGState << /G << /SMask << /S /Luminosity /G 4 0 R >> >> >>",
            ),
            document("/S sh", [], f"/Shading << /S {RAMP.replace('[0] /C1 [1]', '[1] /C1 [0]')} >>"),
        ),
    }
    for title, (odd, usual) in same.items():
        got, want = draw(odd), draw(usual)
        assert want and len(set(want[2])) > 1, (title, "nothing to compare with")
        assert got, (title, "refused")
        worst = max(abs(a - b) for a, b in zip(got[2], want[2]))
        assert worst <= 2, (title, "differs by", worst)
    refused = {
        "a number with an operator behind it": document("1 0 0rg " + BLOCK + AFTER),
        "a name that the page has": document(
            BLOCK + "/X Do " + AFTER,
            [stream("/Y Do", FORM + "/Resources << /XObject << /Z 5 0 R >> >>"), stream(inner, FORM)],
            "/XObject << /X 4 0 R /Y 5 0 R >>",
        ),
        "text without a font": text(WORDS + "/F Tf (abc) Tj"),
        "translucent paint over a painted text clip": document(
            WORDS + "4 Tr (Rag) Tj ET /G gs 1 0 0 rg 0 0 96 80 re f", [FONT], "/Font << /F 4 0 R >> " + HALF
        ),
        "a layer that the page has": form(
            "/OC /L BDC " + inner + "EMC", FORM + "/Resources << >>", "/Properties << /L 5 0 R >>", ["<< /Type /OCG >>"]
        ),
        "a spacing in an array": text(WORDS + "[(ab) 3 Tc (cd)] TJ"),
        "shape and opacity in a knockout group": form(
            "/G gs " + twice + "/H gs " + inner, knockout % "/AIS true /ca .5 >> /H << /AIS false"
        ),
    }
    for title, pdf in refused.items():
        assert draw(pdf) is None, (title, "should be refused")
    print(len(same), "unusual files drawn like the usual ones,", len(refused), "refused")
