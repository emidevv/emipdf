"""Two million marks without a width in one string, all on one letter."""

import random
import struct

from pdf import *

MARKS, KINDS = 2000000, 100
random.seed(5)
shorts = lambda *v: struct.pack(">%dH" % len(v), *(x & 65535 for x in v))


def triangle(x, y, w, h):
    return shorts(1, x, y, x + w, y + h, 2, 0) + b"\1\1\1" + shorts(x, w, -w // 2, y, h // 2, h - h // 2) + b"\0"


glyphs = [triangle(0, 0, 500, 700)] * 2
glyphs += [triangle(random.randrange(900), random.randrange(700, 1500), random.randrange(60, 300), 60) for _ in range(KINDS)]
glyphs = [g + bytes(-len(g) % 2) for g in glyphs]
places = [sum(map(len, glyphs[:i])) for i in range(len(glyphs) + 1)]
tables = {
    b"glyf": b"".join(glyphs),
    b"head": struct.pack(">IIIIHHQQ", 0x10000, 0, 0, 0x5F0F3CF5, 0, 1000, 0, 0) + shorts(0, 0, 1000, 1500, 0, 8, 2, 1, 0),
    b"hhea": struct.pack(">I", 0x10000) + shorts(1000, 0, 0) + bytes(24) + shorts(1),
    b"hmtx": shorts(500, 0) + bytes(2 * len(glyphs)),
    b"loca": struct.pack(">%dI" % len(places), *places),
    b"maxp": struct.pack(">IH", 0x10000, len(glyphs)) + bytes(26),
}
font, body = struct.pack(">IHHHH", 0x10000, len(tables), 0, 0, 0), b""
for tag, data in tables.items():
    font += tag + struct.pack(">III", 0, 12 + 16 * len(tables) + len(body), len(data))
    body += data + bytes(-len(data) % 4)
font += body
text = shorts(1, *random.choices(range(2, 2 + KINDS), k=MARKS)).hex().encode()
o = page(b"BT /F 200 Tf 100 200 Td <" + text + b"> Tj ET", b"/Font << /F 5 0 R >>", pack=True)
o[5] = b"<< /Type /Font /Subtype /Type0 /BaseFont /X /Encoding /Identity-H /DescendantFonts [6 0 R] >>"
o[6] = (
    b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /X /FontDescriptor 7 0 R /DW 0 /W [1 [500]] "
    b"/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> >>"
)
o[7] = (
    b"<< /Type /FontDescriptor /FontName /X /Flags 4 /FontBBox [0 0 1000 1500] /ItalicAngle 0 /Ascent 800 "
    b"/Descent -200 /FontFile2 8 0 R >>"
)
o[8] = stream(font, b"/Length1 %d" % len(font), pack=True)
save(o)
