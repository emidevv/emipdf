#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fonts that a document names but does not bring, or brings damaged, come from the
machine if they are installed there under this name, in whatever spelling.

Run it with build/trial, which looks for fonts in build/fonts."""

from pathlib import Path
from pdfwriter import document, render, stream
import shutil
import struct
import sys
import tempfile

SIZE = 100
STAND_IN = None


def shorts(*values):
    return struct.pack(f">{len(values)}H", *(v & 65535 for v in values))


def program(style):
    """Glyphs 1, 2 and 3 are a, b and c: a box each, further right one by one, and higher for another style."""
    glyphs = [b""]
    for x in (0, 250, 500):
        y = 300 * style
        glyphs.append(shorts(1, x, y, x + 200, y + 250, 3, 0) + bytes([1] * 4) + shorts(x, 200, 0, -200, y, 0, 250, 0))
    places = [sum(map(len, glyphs[:i])) for i in range(len(glyphs) + 1)]
    codes = shorts(4, 32, 0, 4, 4, 1, 0, 99, 65535, 0, 97, 65535, -96, 1, 0, 0)
    tables = {
        b"cmap": shorts(0, 1, 3, 1, 0, 12) + codes,
        b"glyf": b"".join(glyphs),
        b"head": struct.pack(">IIIIHHQQ", 0x10000, 0, 0, 0x5F0F3CF5, 0, 1000, 0, 0)
        + shorts(0, 0, 1000, 1000, 0, 8, 2, 1, 0),
        b"hhea": struct.pack(">I", 0x10000) + shorts(1000, 0, 0) + bytes(24) + shorts(len(glyphs)),
        b"hmtx": shorts(1000, 0, 1000, 0, 1000, 250, 1000, 500),
        b"loca": struct.pack(f">{len(places)}I", *places),
        b"maxp": struct.pack(">IH", 0x10000, len(glyphs)) + bytes(26),
    }
    font, body = struct.pack(">IHHHH", 0x10000, len(tables), 0, 0, 0), b""
    for tag, data in tables.items():
        font += tag + struct.pack(">III", 0, 12 + 16 * len(tables) + len(body), len(data))
        body += data + bytes(-len(data) % 4)
    return font + body


def simple(name, embedded=""):
    return [
        f"<< /Type /Font /Subtype /TrueType /BaseFont /{name} /Encoding /WinAnsiEncoding /FirstChar 97 /LastChar 99 "
        "/Widths [1000 1000 1000] /FontDescriptor 5 0 R >>",
        f"<< /Type /FontDescriptor /FontName /{name} /Flags 32 {embedded} >>",
    ]


def composite(name, more=""):
    return [
        f"<< /Type /Font /Subtype /Type0 /BaseFont /{name} /Encoding /Identity-H /DescendantFonts [6 0 R] {more} >>",
        f"<< /Type /FontDescriptor /FontName /{name} /Flags 32 >>",
        f"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /{name} /DW 1000 /FontDescriptor 5 0 R "
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> >>",
    ]


def cases():
    """The font, its text, and what is to be seen: a glyph and its style."""
    for name in ("TestFace", "Test#20Face", "ABCDEF+TestFace", "TestFacePSMT", "TestFace-Regular", "testface"):
        yield name, simple(name), "(b)", (2, 0)
    for name in ("TestFace,Bold", "TestFacePS-BoldMT", "ABCDEF+TestFace-Bold", "TestFace,Bold#20"):
        yield name, simple(name), "(a)", (1, 1)
    for name in ("LoneFace,Bold", "LoneFace,Italic", "LoneFace,BoldItalic"):
        yield name, simple(name), "(b)", (2, 0)
    for name in ("OtherFace,Italic", "OtherFace-ObliqueMT"):
        yield name, simple(name), "(c)", (3, 2)
    for name in ("TestFace,Italic", "TestFaces", "NoFace", "Helvetica", "Symbol", "BrokenFace"):
        yield name, simple(name), "(a)", STAND_IN
    yield "a character that the font does not have", simple("TestFace"), "(d)", STAND_IN
    broken = "<< /Filter /FlateDecode /Length1 900 /Length 9 >>\nstream\nno flate!\nendstream"
    yield "damaged program", [*simple("ABCDEF+TestFace", "/FontFile2 6 0 R"), broken], "(c)", (3, 0)
    yield "damaged and nowhere", [*simple("ABCDEF+NoFace", "/FontFile2 6 0 R"), broken], "(c)", STAND_IN
    # Characters are the numbers of glyphs if nothing says what they are.
    yield "numbers", composite("TestFace,Bold"), "<0002>", (2, 1)
    unicode = stream("1 begincodespacerange <0000> <ffff> endcodespacerange 1 beginbfchar <0007> <0063> endbfchar")
    yield "characters", [*composite("TestFace", "/ToUnicode 7 0 R"), unicode], "<0007>", (3, 0)
    yield "a number among characters", [*composite("TestFace", "/ToUnicode 7 0 R"), unicode], "<0001>", (1, 0)


def seen(picture):
    """The box in the picture, if there is nothing else."""
    dark = {(x, y) for y in range(SIZE) for x in range(SIZE) if picture[2][3 * ((SIZE - 1 - y) * SIZE + x)] < 128}
    for glyph in (1, 2, 3):
        for style in (0, 1, 2):
            left, low = 25 * (glyph - 1), 30 * style
            if dark == {(x, y) for x in range(left, left + 20) for y in range(low, low + 25)}:
                return glyph, style
    return STAND_IN


def main(binary, folder):
    folder = Path(folder)
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "more").mkdir(parents=True)
    for name, style in (("Test Face", 0), ("Test Face Bold", 1), ("more/Other_Face-Italic", 2), ("Helvetica", 0), ("Symbol", 0)):
        (folder / f"{name}.ttf").write_bytes(program(style))
    (folder / "Lone Face.ttf").write_bytes(program(0))
    (folder / "Broken Face.ttf").write_bytes(program(0)[:300])
    done = 0
    with tempfile.TemporaryDirectory() as work:
        for name, font, text, want in cases():
            pdf = document(f"BT /F {SIZE} Tf {text} Tj ET", font, "/Font << /F 4 0 R >>", (SIZE, SIZE))
            picture = render(work, binary, pdf, SIZE)
            assert picture and seen(picture) == want, (name, picture and seen(picture), want)
            assert want or min(picture[2]) < 128, (name, "nothing is drawn")
            done += 1
    shutil.rmtree(folder)
    print(done, "fonts that are installed or not passed")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
