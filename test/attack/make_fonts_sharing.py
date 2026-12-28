"""A thousand fonts with one program of 60,000 names and 300,000 segments, each asked for characters that it does not have."""

import struct

from pdf import *

FONTS, NAMES, SEGMENTS = 1000, 60000, 300000
shorts = lambda *v: struct.pack(">%dH" % len(v), *(x & 65535 for x in v))
box = shorts(1, 0, 0, 1000, 1000, 3, 0) + b"\1\1\1\1" + shorts(0, 1000, 0, -1000, 0, 0, 1000, 0)
groups = b"".join(struct.pack(">III", 3 * i, 3 * i, 1) for i in range(SEGMENTS))
tables = {
    b"cmap": shorts(0, 1, 3, 10)
    + struct.pack(">I", 12)
    + shorts(12, 0)
    + struct.pack(">III", 16 + len(groups), 0, SEGMENTS)
    + groups,
    b"glyf": box * 2,
    b"head": struct.pack(">IIIIHHQQ", 0x10000, 0, 0, 0x5F0F3CF5, 0, 1000, 0, 0)
    + shorts(0, 0, 1000, 1000, 0, 8, 2, 1, 0),
    b"hhea": struct.pack(">I", 0x10000) + shorts(1000, 0, 0) + bytes(24) + shorts(1),
    b"hmtx": shorts(1000, 0) + bytes(2 * NAMES),
    b"loca": struct.pack(">II", 0, len(box)) + struct.pack(">I", 2 * len(box)) * (NAMES - 1),
    b"maxp": struct.pack(">IH", 0x10000, NAMES) + bytes(26),
    b"post": struct.pack(">I", 0x20000)
    + bytes(28)
    + shorts(NAMES, *range(258, 258 + NAMES))
    + b"".join(b"\6x%05d" % i for i in range(NAMES)),
}
font, body = struct.pack(">IHHHH", 0x10000, len(tables), 0, 0, 0), b""
for tag, data in tables.items():
    font += tag + struct.pack(">III", 0, 12 + 16 * len(tables) + len(body), len(data))
    body += data + bytes(-len(data) % 4)
font += body
text = b" ".join(b"/F%d 5 Tf 1 0 0 1 %d %d Tm (!~ABCDEFGH) Tj" % (i, i % 10 * 50, i // 10 * 5) for i in range(FONTS))
o = page(
    b"BT " + text + b" ET", b"/Font << " + b" ".join(b"/F%d %d 0 R" % (i, 20 + i) for i in range(FONTS)) + b" >>", pack=True
)
o[7] = (
    b"<< /Type /FontDescriptor /FontName /X /Flags 32 /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 "
    b"/Descent -200 /FontFile2 8 0 R >>"
)
o[8] = stream(font, b"/Length1 %d" % len(font), pack=True)
o[9] = b"<< /Type /Encoding /Differences [65 %s] >>" % b" ".join(b"/a%d" % i for i in range(60))
for i in range(FONTS):
    o[20 + i] = (
        b"<< /Type /Font /Subtype /TrueType /BaseFont /X /Encoding 9 0 R /FontDescriptor 7 0 R /FirstChar 33 "
        b"/LastChar 34 /Widths [500 %d] >>" % i
    )
save(o)
