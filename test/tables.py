#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cross-reference tables and object streams that are written in another way than
usual, or damaged a little. All pages have to be found."""

import base64
import sys
import tempfile
import zlib
from pathlib import Path
from trees import CODE, HIGH, PAGE, draw, drawing, node, objects, refs, tree

WANTED = {n: (n, HIGH) for n in (1, 3, 10)}


def lay(texts, front=b""):
    pdf, places = front + b"%PDF-1.7\n", {}
    for i, text in texts.items():
        places[i] = len(pdf) - len(front)
        pdf += f"{i} 0 obj\n".encode() + (text if isinstance(text, bytes) else text.encode()) + b"\nendobj\n"
    return pdf, places


def end(pdf, start, front=b""):
    return pdf + b"startxref\n%d\n%%%%EOF\n" % (start - len(front))


def table(texts, line=" \n", step=0, size=None, front=b"", shift=0, first=0):
    """With a line end of the rows, so many of them in a subsection, a wrong /Size, bytes in front of the file."""
    pdf, places = lay(texts, front)
    top = max(places) + 1
    rows = [f"{places[i] + shift:010d} 00000 n{line}" if i in places else f"0000000000 65535 f{line}" for i in range(top)]
    step = step or top
    text = "".join(f"{i + first} {len(rows[i : i + step])}\n" + "".join(rows[i : i + step]) for i in range(0, top, step))
    trailer = f"trailer << /Size {size or top} /Root 1 0 R >>\n"
    return end(pdf + b"xref\n" + (text + trailer).encode(), len(pdf), front)


def high(number):
    """Page 3 has a number of its own subsection."""
    kids = refs(1, 10).replace(f"{PAGE + 3} 0 R", f"{number} 0 R")
    texts = objects({2: node(kids, "10")})
    texts[number] = texts.pop(PAGE + 3)
    pdf, places = lay(texts)
    text = "xref\n0 1\n0000000000 65535 f \n" + "".join(f"{i} 1\n{places[i]:010d} 00000 n \n" for i in sorted(places))
    return end(pdf + f"{text}trailer << /Size {number + 1} /Root 1 0 R >>\n".encode(), len(pdf))


def packing(data, fields="", filters="/FlateDecode"):
    return f"<< {fields} /Filter [{filters}] /Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream"


def table_stream(texts, packed=None, widths=(1, 4, 2), sparse=False, size=None):
    """packed: where the objects of object streams are, number of the stream and place in it"""
    pdf, places = lay(texts)
    own = max([*places, *(packed or {})]) + 1
    places[own] = len(pdf)
    entries = {i: (1, place, 0) for i, place in places.items()} | {i: (2, *w) for i, w in (packed or {}).items()}
    every = sorted(entries) if sparse else range(own + 1)
    rows = (zip(entries.get(i, (0, 0, 0)), widths) for i in every)
    data = b"".join(v.to_bytes(w, "big") for row in rows for v, w in row if w)
    fields = f"/Type /XRef /Size {size or own + 1} /Root 1 0 R /W [{' '.join(map(str, widths))}]"
    if sparse:
        fields += f" /Index [{' '.join(f'{i} 1' for i in every)}]"
    pdf += f"{own} 0 obj\n".encode() + packing(zlib.compress(data), fields) + b"\nendobj\n"
    return end(pdf, places[own])


def packed(
    order=None, gap="\n", fields="/Type /ObjStm", number=None, filters="/FlateDecode", pack=zlib.compress, more=0, count="10"
):
    """All but the streams are in one object stream."""
    texts = objects({2: node(refs(1, 10), count)} | {100 + i: f"<< /A {i} >>" for i in range(more)})
    inside = {i: text for i, text in texts.items() if "stream" not in text}
    starts, body = {}, ""
    for i in order(inside) if order else inside:
        starts[i] = len(body)
        body += inside[i] + gap
    head = " ".join(f"{i} {starts[i]}" for i in inside) + " "
    fields += f" /First {len(head)}" + (f" /N {number or len(inside)}" if number != 0 else "")
    outside = {i: text for i, text in texts.items() if i not in inside}
    outside[9999] = packing(pack((head + body).encode()), fields, filters)
    return table_stream(outside, {i: (9999, k) for k, i in enumerate(inside)})


def apiece(changes):
    """Each page and each node in an object stream of its own."""
    texts, places = objects(changes), {}
    for i in [i for i, text in texts.items() if "stream" not in text]:
        data = zlib.compress(f"{i} 0 {texts.pop(i)}".encode())
        texts[5000 + i] = packing(data, f"/Type /ObjStm /N 1 /First {len(f'{i} 0 ')}")
        places[i] = (5000 + i, 0)
    return table_stream(texts, places)


def far(megabytes, count="10"):
    """The pages that are drawn, each in an object stream of its own and behind so many blanks"""

    def pack(data, end=zlib.Z_FULL_FLUSH):
        packer = zlib.compressobj(9, zlib.DEFLATED, -15)
        return packer.compress(data) + packer.flush(end)

    texts, places, blanks = objects({2: node(refs(1, 10), count)}), {}, pack(b" " * (1 << 20)) * megabytes
    for i in (PAGE + n for n in WANTED):
        front, page = f"{i} {megabytes << 20} ".encode(), pack(texts.pop(i).encode(), zlib.Z_FINISH)
        # Its checksum is missing.
        texts[9000 + i] = packing(b"\x78\x9c" + pack(front) + blanks + page, f"/Type /ObjStm /N 1 /First {len(front)}")
        places[i] = (9000 + i, 0)
    return table_stream(texts, places)


def damaged(data):
    """Behind the pages."""
    data = bytearray(zlib.compress(data))
    data[len(data) * 3 // 4] ^= 255
    return bytes(data)


def around(texts):
    """No table, and the data of a stream are another file. Only an object behind it tells its length."""
    data = tree({CODE + n: drawing(11 - n) for n in range(1, 11)}) * 3
    return lay(texts | {60: b"<< /Length 61 0 R >>\nstream\n" + data + b"\nendstream", 61: str(len(data))})[0]


def bare(pdf):
    """Without the stream of the table."""
    return pdf[: pdf.rindex(b"endobj", 0, pdf.rindex(b"/Type /XRef")) + 7]


def cases():
    plain = objects({})
    yield "no table", lay(plain)[0]
    yield "no table, one part of a line behind the last object", lay(plain)[0] + b"12 0 ob"
    yield "a file in a file", around(plain)
    for line in ("\n", "\r\n", " \r\n", "   \n", "    \r\n", "\t\r"):
        yield f"rows end with {line!r}", table(plain, line)
        yield f"pairs of rows end with {line!r}", table(plain, line, 2)
    yield "one row each", table(plain, step=1)
    yield "a size too small", table(plain, size=3)
    yield "a size too large", table(plain, size=10**9)
    yield "numbers from one on", table(plain, first=1)
    yield "bytes in front", table(plain, front=b"some lines of a letter\n" * 40)
    yield "places counted with the bytes in front", table(plain, front=b"another file\n", shift=13)
    yield "places a little wrong", table(plain, shift=-3)
    yield "much behind the end", table(plain) + 50000 * b"\0"
    for number in (70000, 9999999, 2**24, 2**27 - 1):
        yield f"object {number}", high(number)
    for widths in ((1, 4, 0), (0, 4, 0), (1, 8, 8), (8, 3, 1), (2, 2, 0)):
        yield f"fields of {widths} bytes", table_stream(plain, widths=widths, sparse=not widths[0])
    yield "a pair of numbers for each row", table_stream(plain, sparse=True)
    yield "more objects than bytes", table_stream(plain, sparse=True, size=500000)
    yield "object stream", packed()
    yield "backwards", packed(order=reversed)
    yield "no order", packed(order=lambda v: sorted(v, key=lambda i: i * 7 % 11))
    yield "nothing between them", packed(gap="")
    yield "comments between them", packed(gap=" % endobj >>\n")
    yield "without a type", packed(fields="")
    yield "without a number", packed(number=0)
    yield "a number too small", packed(number=2)
    yield "a number too large", packed(number=99)
    yield "an extension of itself", packed(fields="/Type /ObjStm /Extends 9999 0 R")
    yield "without a checksum", packed(pack=lambda v: zlib.compress(v)[:-4])
    yield "a wrong checksum", packed(pack=lambda v: zlib.compress(v)[:-4] + b"1234")
    yield "damaged at the end", packed(pack=damaged, more=5000)
    yield "damaged, and without a table", bare(packed(pack=damaged, more=5000))
    yield "without a count", packed(more=5000, count="0")
    yield "damaged at the end, and without a count", packed(pack=damaged, more=5000, count="0")
    yield "backwards, and without a count", packed(order=reversed, more=5000, count="0")
    yield "packed, and without a table", bare(packed())
    yield "far behind", far(40)
    yield "farther than all of it can be kept", far(250)
    yield "far behind, and without a count", far(250, "0")
    yield "packed twice", packed(filters="/FlateDecode /FlateDecode", pack=lambda v: zlib.compress(zlib.compress(v)))
    text = "/ASCII85Decode /FlateDecode"
    yield "as text", packed(filters=text, pack=lambda v: base64.a85encode(zlib.compress(v)) + b"~>")


def main(binary):
    with tempfile.TemporaryDirectory() as name:
        done = 0
        for title, pdf in cases():
            assert draw(binary, Path(name), pdf, WANTED) == (10, WANTED), title
            done += 1
        # One node has less than it says, so the root counts a page too many.
        changes = {2: node(f"3 0 R {refs(2, 10)}", "11"), 3: node(refs(1, 1), "2", "")}
        assert draw(binary, Path(name), apiece(changes), WANTED) == (11, WANTED)
        done += 1
        print(done, "tables and object streams read")


if __name__ == "__main__":
    main(sys.argv[1])
