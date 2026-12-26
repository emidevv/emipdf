"""Small fonts, one letter of each: outlines far from their origin that the matrix of the text brings back, sides that
begin at almost the same height, numbers of 2^31 where a glyph or a count is meant, a thousand glyphs with one name, and
a compact font that names two lists of glyphs."""

from pdf import *
import struct

LARGE = 2**31 - 1
HSBW, RMOVE, HLINE, VLINE, CLOSE, END = b"\x0d", b"\x15", b"\x06", b"\x07", b"\x09", b"\x0e"
DIV, OTHER, SEAC = b"\x0c\x0c", b"\x0c\x10", b"\x0c\x06"


def code(*words):
    """Type 1 charstrings: numbers, and operators as bytes."""
    out = b""
    for v in words:
        if not isinstance(v, bytes):
            size = abs(v) - 108
            v = (
                bytes([v + 139])
                if size < 0
                else b"\xff" + struct.pack(">i", v)
                if size > 1023
                else bytes([(247 if v > 0 else 251) + (size >> 8), size & 255])
            )
        out += v
    return out


def cipher(data, key):
    out = bytearray()
    for b in data:
        out.append(b ^ key >> 8)
        key = (out[-1] + key) * 52845 + 22719 & 65535
    return bytes(out)


def type1(letter, more=0):
    plain = b"xxxxdup /Private 8 dict dup begin 2 index /CharStrings %d dict dup begin\n" % (2 + more)
    for name, body in [(b".notdef", END), (b"A", letter)] + [(b"B", END)] * more:
        body = cipher(b"xxxx" + code(0, 600, HSBW) + body, 4330)
        plain += b"/%s %d RD %s ND\n" % (name, len(body), body)
    return (
        b"%!PS-AdobeFont-1.0: F\n/FontMatrix [0.001 0 0 0.001 0 0] def /Encoding StandardEncoding def\n"
        b"currentfile eexec\n" + cipher(plain + b"end end\n", 55665) + b"\n" + b"0" * 512 + b"\ncleartomark"
    )


def index(*items):
    at = [1 + sum(map(len, items[:i])) for i in range(len(items) + 1)]
    return struct.pack(">HB%dH" % len(at), len(items), 2, *at) + b"".join(items) if items else bytes(2)


def compact():
    """The operands 48 and 49 of one operator are the places of 2 and of 99 glyphs."""
    few, many = index(END, END), index(*[END] * 99)
    start = b"\1\0\4\1" + index(b"F")
    top = lambda at: index(
        b"\x8b" * 47 + b"\x1d" + struct.pack(">i", at) + b"\x1d" + struct.pack(">i", at + len(few)) + b"\x11"
    )
    return start + top(len(start) + len(top(0)) + 4) + index() + index() + few + many


BLOCK = code(400, HLINE, 700, VLINE, -400, HLINE, CLOSE, END)
far = [code(sign * LARGE, 0, RMOVE) * times for sign in (1, -1) for times in (1, 7, 101, 333)]
steps = [
    code(0, 0, RMOVE, 200, HLINE, 1)
    + code(LARGE, DIV) * n
    + code(VLINE, 200, HLINE, 700, VLINE, -400, HLINE, CLOSE, END)
    for n in (30, 33, 34)
]
numbers = [
    code(1) + code(LARGE, DIV) * 9 + code(0, 0, OTHER) + BLOCK,  # tiny, taken for a zero
    code(0, LARGE, LARGE, OTHER) + BLOCK,
    code(0, LARGE, 1, 2, DIV, DIV, 0, OTHER) + BLOCK,
    code(0, 0, 0, LARGE, 1, 2, DIV, DIV, 65, SEAC),
    code(0, 0, 0, 65, -LARGE, SEAC),
]
fonts = [(type1(f + BLOCK), len(f) // 7 * (LARGE if f[1] < 128 else -LARGE)) for f in far]
fonts += [(type1(letter), 0) for letter in steps + numbers] + [(type1(BLOCK, 1000), 0), (compact(), 0)]
text, o = b"", {}
for k, (program, shift) in enumerate(fonts):
    text += b"/F%d 13.7 Tf " % k
    for x, y in ((3, 485), (180, 180), (490, 2)):
        text += b"1 0 0 1 %.4f %d Tm (A) Tj " % (x + 3 * (k % 5) - shift * 0.0137, y - 13 * (k % 7) if y > 13 else y)
    o[5 + 3 * k] = (
        b"<< /Type /Font /Subtype /Type1 /BaseFont /F /FirstChar 65 /LastChar 65 /Widths [600] "
        b"/FontDescriptor %d 0 R >>" % (6 + 3 * k)
    )
    plain = program[0] == 37
    o[6 + 3 * k] = (
        b"<< /Type /FontDescriptor /FontName /F /Flags 4 /FontBBox [0 0 1000 1000] /ItalicAngle 0 "
        b"/Ascent 800 /Descent 0 /CapHeight 700 /StemV 80 /%s %d 0 R >>"
        % (b"FontFile" if plain else b"FontFile3", 7 + 3 * k)
    )
    o[7 + 3 * k] = stream(program, b"" if plain else b"/Subtype /Type1C", pack=True)
save(
    {
        **page(
            b"BT " + text + b"ET",
            b"/Font << " + b" ".join(b"/F%d %d 0 R" % (k, 5 + 3 * k) for k in range(len(fonts))) + b" >>",
        ),
        **o,
    }
)
