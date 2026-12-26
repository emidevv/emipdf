"""400 fonts with a character map of 32,000 segments in good order, and a text of characters that it does not have."""

import struct

from pdf import *

COUNT = 32000
shorts = lambda *v: struct.pack(">%dH" % len(v), *(x & 65535 for x in v))
ends = [0x300 + 2 * i for i in range(COUNT - 1)] + [65535]
segments = (
    shorts(4, 0, 0, 2 * COUNT, 0, 0, 0)
    + shorts(*ends)
    + shorts(0)
    + shorts(*ends)
    + shorts(*[1] * COUNT)
    + bytes(2 * COUNT)
)
box = shorts(1, 0, 0, 1000, 1000, 3, 0) + b"\1\1\1\1" + shorts(0, 1000, 0, -1000, 0, 0, 1000, 0)
tables = {
    b"cmap": shorts(0, 4)
    + b"".join(shorts(*k) + struct.pack(">I", 36) for k in ((0, 3), (1, 0), (3, 0), (3, 1)))
    + segments,
    b"glyf": box * 4,
    b"head": struct.pack(">IIIIHHQQ", 0x10000, 0, 0, 0x5F0F3CF5, 0, 1000, 0, 0)
    + shorts(0, 0, 1000, 1000, 0, 8, 2, 1, 0),
    b"hhea": struct.pack(">I", 0x10000) + shorts(1000, 0, 0) + bytes(24) + shorts(4),
    b"hmtx": shorts(1000, 0) * 4,
    b"loca": struct.pack(">5I", *(len(box) * i for i in range(5))),
    b"maxp": struct.pack(">IH", 0x10000, 4) + bytes(26),
}
font, body = struct.pack(">IHHHH", 0x10000, len(tables), 0, 0, 0), b""
for tag, data in tables.items():
    font += tag + struct.pack(">III", 0, 12 + 16 * len(tables) + len(body), len(data))
    body += data + bytes(-len(data) % 4)
font += body
# Not the codes of a space, as a page with a missing space is left to the library.
codes = bytes(c for c in range(256) if c not in (32, 160)).hex().encode()
o = page(
    b"BT " + b" ".join(b"/F%d 3 Tf 1 0 0 1 5 %d Tm <%s> Tj" % (i, 490 - i, codes) for i in range(400)) + b" ET",
    b"/Font << " + b" ".join(b"/F%d %d 0 R" % (i, 20 + i) for i in range(400)) + b" >>",
    pack=True,
)
o[7] = (
    b"<< /Type /FontDescriptor /FontName /X /Flags 4 /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 "
    b"/Descent -200 /FontFile2 8 0 R >>"
)
o[8] = stream(font, b"/Length1 %d" % len(font), pack=True)
for i in range(400):
    o[20 + i] = (
        b"<< /Type /Font /Subtype /TrueType /BaseFont /X /FontDescriptor 7 0 R /FirstChar 0 /LastChar 0 /Widths [%d] >>"
        % (500 + i)
    )
save(o)
