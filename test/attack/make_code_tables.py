"""A font whose CMap has 60,000 ranges of one code each, on top of 30 CMaps like it, and as many entries in /ToUnicode."""

from pdf import *

HEAD = (
    b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /X def /CMapType 1 def\n"
    b"1 begincodespacerange <0000> <ffff> endcodespacerange\n"
)
TAIL = b"\nendcmap end end"


def table(kind, line, codes):
    out = []
    for k in range(0, len(codes), 100):
        part = codes[k : k + 100]
        out.append(b"%d begin%s\n%s\nend%s" % (len(part), kind, b"\n".join(line(c) for c in part), kind))
    return HEAD + b"\n".join(out) + TAIL


CODES = [c * 7919 % 65536 for c in range(60000)]
text = b"".join(
    b"BT /F 9 Tf %d %d Td <%s> Tj ET\n"
    % (k % 7 * 70, 490 - k % 60 * 8, b"".join(b"%04x" % (k * 31 + j) for j in range(16)))
    for k in range(2000)
)
o = page(text, b"/Font << /F 5 0 R >>", pack=True)
o[5] = (
    b"<< /Type /Font /Subtype /Type0 /BaseFont /Helvetica /Encoding 10 0 R /ToUnicode 6 0 R /DescendantFonts [7 0 R] >>"
)
o[6] = stream(table(b"bfchar", lambda c: b"<%04x> <00410042%04x>" % (c, c), CODES), pack=True)
o[7] = (
    b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Helvetica /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) "
    b"/Supplement 0 >> /FontDescriptor 8 0 R /W [" + b"".join(b"%d [%d] " % (c, c % 900) for c in CODES) + b"] >>"
)
o[8] = (
    b"<< /Type /FontDescriptor /FontName /Helvetica /Flags 32 /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 "
    b"/Descent -200 /CapHeight 700 /StemV 80 >>"
)
for k in range(31):
    o[10 + k] = stream(
        table(b"cidrange", lambda c: b"<%04x> <%04x> %d" % (c, c, (c + k) % 65536), CODES[k::31] if k else CODES),
        b"/Type /CMap /CMapName /X " + (b"/UseCMap %d 0 R" % (11 + k) if k < 30 else b""),
        pack=True,
    )
save(o)
