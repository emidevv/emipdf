#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""What viewers pass over must leave the picture as it is, and unusual ways to
say a thing must give the picture of the usual one. The rest is refused."""

from damaged import objects, write
from pdfwriter import document, render, stream
import base64
import struct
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
    def draw(chars, enc, order, to_unicode=""):
        face = (
            "<< /Type /Font /Subtype /Type0 /BaseFont /Helvetica /Encoding /"
            + enc
            + " /DescendantFonts [5 0 R] "
            + to_unicode
            + " >>"
        )
        child = (
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Helvetica /DW 1000 "
            "/CIDSystemInfo << /Registry (Adobe) /Ordering (" + order + ") /Supplement 0 >> >>"
        )
        data = document("BT /F 16 Tf 8 20 Td <" + chars + "> Tj ET", [face, child], "/Font << /F 4 0 R >>")
        return render(work, binary, data, 96)

    plain = draw("00410042", "UniJIS-UCS2-H", "Japan1")
    assert plain and min(plain[2]) < 64
    assert plain == draw("004103780042", "UniJIS-UCS2-H", "Japan1")
    named = draw("0041", "Identity-H", "Identity", "/ToUnicode /Identity-H")
    normal = document("BT /F 16 Tf 8 20 Td (A) Tj ET", [FONT], "/Font << /F 4 0 R >>")
    assert named and named == render(work, binary, normal, 96)
    assert draw("0041", "Identity-H", "Identity") is None


if __name__ == "__main__":
    folder = tempfile.TemporaryDirectory(prefix="tolerance-")
    mapped_codes(folder.name, sys.argv[1])
    draw = lambda pdf: render(folder.name, sys.argv[1], bytes(pdf), 96)
    plain = document(BLOCK + AFTER)
    text = lambda code: document(code, [FONT], "/Font << /F 4 0 R >>")
    form = lambda code, fields=FORM, extra="", more=(): document(
        BLOCK + "/X Do " + AFTER, [stream(code, fields), *more], f"/XObject << /X 4 0 R >> {extra}"
    )
    state = lambda code, fields: document(code, [], f"/ExtGState << /G << {fields} >> >>")
    inner = "0 1 0 rg 20 20 50 40 re f "
    knockout = FORM + "/Group << /S /Transparency /K true >> /Resources << /ExtGState << /G << %s >> >> >>"
    inks = "0 1 1 0 k 5 5 40 30 re f 1 0 0 0 k 50 40 40 30 re f 0 0 0 1 k 5 50 9 9 re f"
    profile, printed = stream(inks_profile(), "/N 4"), "/OutputIntents [<< /S /GTS_PDFX /DestOutputProfile 4 0 R >>] "
    catalog = lambda pdf, more: bytes(pdf).replace(b"/Type /Catalog", b"/Type /Catalog " + more.encode())
    rebuilt = lambda pdf: write(objects(pdf))
    ticks = [f"{i} 20 m {i} 24 l S" for i in range(10, 85)] + ["5 20 m 90 20 l S"]
    same = {
        "ticks followed by an axis": (document(" ".join(ticks)), document(" n ".join(ticks))),
        "unknown words": (document(BLOCK + "frob 1 2 (a) whatever /N zz " + AFTER), plain),
        "names of nothing": (document(BLOCK + "/N Do /N sh /N gs " + AFTER), plain),
        "Tf without operands": (document(BLOCK + "BT Tf /F Tf ET " + AFTER), plain),
        "an undefined font name": (
            text(WORDS + "/Other 20 Tf (abc) Tj /F 18 Tf (fg) Tj ET"),
            document(
                WORDS + "/Other 20 Tf (abc) Tj /F 18 Tf (fg) Tj ET",
                [FONT, "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >>"],
                "/Font << /F 4 0 R /Other 5 0 R >>",
            ),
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
        "a line that begins far away": (document(REMOTE + LINE), document(LINE)),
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
        "too many unknown words": document(BLOCK + "what " * 17 + AFTER),
        "a number with an operator behind it": document("1 0 0rg " + BLOCK + AFTER),
        "a word of the file": document(BLOCK + "endobj " + AFTER),
        "a name that the page has": document(
            BLOCK + "/X Do " + AFTER,
            [stream("/Y Do", FORM + "/Resources << /XObject << /Z 5 0 R >> >>"), stream(inner, FORM)],
            "/XObject << /X 4 0 R /Y 5 0 R >>",
        ),
        "text without a font": text(WORDS + "/F Tf (abc) Tj"),
        "a mark in text that is shown": text(WORDS + "4 Tr (Rag) Tj ET 1 0 0 rg 0 0 96 80 re f"),
        "a colour without numbers after another": document("1 0 0 rg sc 5 5 40 30 re f"),
        "a spacing in an array": text(WORDS + "[(ab) 3 Tc (cd)] TJ"),
        "a picture in default colours": document(
            BLOCK + "/I Do",
            [SAMPLES],
            "/XObject << /I 4 0 R >> /ColorSpace << /DefaultGray [/CalGray << /WhitePoint [.95 1 1.09] /Gamma 3 >>] >>",
        ),
        "shape as opacity in a knockout group": form("/G gs " + inner, knockout % "/AIS true /ca .5"),
        "pages of a branch that says it has none": rebuilt(
            document(BLOCK + AFTER).replace(b"/Count 1 /Kids [3 0 R]", b"/Count 0 /Kids [3 0 R]")
        ),
    }
    for title, pdf in refused.items():
        assert draw(pdf) is None, (title, "should be refused")
    print(len(same), "unusual files drawn like the usual ones,", len(refused), "refused")
