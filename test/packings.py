#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A page is the same whatever filters its streams have, contents and all others, and into
however many streams its contents are cut. A code that is not complete is refused.

    python3 test/packings.py build/native
"""

from base64 import a85encode
from itertools import count
from pdfwriter import document, jpeg, render
import random
import re
import struct
import sys
import tempfile
import zlib


def ascii85(data):
    return a85encode(data, wrapcol=61) + b"\n~>"


def digits(data):
    return re.sub(rb"(.{67})", rb"\1\r\n", data.hex().encode()) + b">"


def runs(data):
    out = bytearray()
    for m in re.finditer(rb"(.)\1{1,127}|(?:(.)(?!\2)){1,128}", data, re.S):
        out += bytes([257 - len(m[0])]) + m[1] if m[1] else bytes([len(m[0]) - 1]) + m[0]
    return bytes(out) + b"\x80"


def joined(codes):
    bits = "".join(f"{code:0{size}b}" for code, size in codes)
    bits += "0" * (-len(bits) % 8)
    return int(bits, 2).to_bytes(len(bits) // 8, "big")


def words(data, early=1):
    """The codes for the data, each with its width, and the width of the next one. Code 258 is the first string."""
    codes, table, width, word = [], {}, 9, b""
    for c in data:
        if not word or word + bytes([c]) in table:
            word += bytes([c])
            continue
        codes.append((table.get(word, word[0]), width))
        table[word + bytes([c])] = 258 + len(table)
        word = bytes([c])
        width += 257 + len(table) + early == 1 << width
        if len(table) == 3800:
            codes.append((256, width))
            table, width = {}, 9
    codes += [(table.get(word, word[0]), width)] if word else []
    return codes, width + (258 + len(table) + early == 1 << width)


def lzw(data, early=1):
    """Code 256 empties the table, and 257 is the end."""
    codes, width = words(data, early)
    return joined([(256, 9), *codes, (257, width)])


def rows(data):
    """Each row is written as the difference to the one before (predictor 12). The last one ends early."""
    above, out = bytes(23), bytearray()
    for i in range(0, len(data), 23):
        row = data[i : i + 23]
        out += b"\2" + bytes((a - b) & 255 for a, b in zip(row, above))
        above = row
    return bytes(out)


def beside(bits, colors, columns):
    """Each sample is written as the difference to the one before of the same colour (predictor 2)."""
    size, mask = bits * colors * columns // 8, (1 << bits) - 1

    def pack(data):
        out = b""
        for i in range(0, len(data), size):
            row = data[i : i + size]
            n = 8 * len(row) // bits
            whole = int.from_bytes(row[: n * bits // 8], "big")
            v = [whole >> bits * k & mask for k in reversed(range(n))]
            v = [(b - a & mask, bits) for a, b in zip([0] * colors + v, v)]
            out += (joined(v) if v else b"") + row[n * bits // 8 :]
        return zlib.compress(out)

    return "FlateDecode", "Fl", f"<< /Predictor 2 /BitsPerComponent {bits} /Colors {colors} /Columns {columns} >>", pack


# The two names of a filter, its parameters, and the way back.
A85 = ("ASCII85Decode", "A85", "null", ascii85)
HEX = ("ASCIIHexDecode", "AHx", "null", digits)
RUN = ("RunLengthDecode", "RL", "null", runs)
LZW = ("LZWDecode", "LZW", "null", lzw)
LATE = ("LZWDecode", "LZW", "<< /EarlyChange 0 >>", lambda data: lzw(data, 0))
FLATE = ("FlateDecode", "Fl", "null", zlib.compress)
FLATE_ROWS = ("FlateDecode", "Fl", "<< /Predictor 12 /Columns 23 >>", lambda data: zlib.compress(rows(data)))
LZW_ROWS = ("LZWDecode", "LZW", "<< /Predictor 15 /Columns 23 >>", lambda data: lzw(rows(data)))
CRYPT = ("Crypt", "Crypt", "<< /Type /CryptFilterDecodeParms /Name /Identity >>", bytes)
CHAINS = [
    *([v] for v in (A85, HEX, RUN, LZW, LATE, FLATE, FLATE_ROWS, LZW_ROWS)),
    *([v, FLATE] for v in (A85, HEX, RUN, LZW, FLATE, CRYPT)),
    *([A85, v] for v in (RUN, LZW, LATE, FLATE_ROWS, HEX, A85)),
    [FLATE, A85],
    [HEX, RUN, LZW_ROWS],
    [CRYPT, A85, RUN, FLATE_ROWS],
    [A85, HEX, LZW, FLATE, RUN, FLATE_ROWS, FLATE],
    *([beside(*v)] for v in ((1, 3, 8), (2, 1, 12), (4, 3, 2), (8, 2, 5), (16, 3, 4))),
]
# The last filter of a picture can be one of these.
DCT = ("DCTDecode", "DCT", "null", bytes)
FAX = ("CCITTFaxDecode", "CCF", "<< /K -1 /Columns 16 >>", bytes)


def spellings(chain):
    """All that a dictionary can say about the same filters."""
    for short in range(2):
        names = " ".join("/" + v[short] for v in chain)
        params = " ".join(v[2] for v in chain)
        yield f"/Filter [{names}] /DecodeParms [{params}]"
        if len(chain) == 1:
            yield f"/Filter {names} /DecodeParms {params}"
            yield f"/Filter [ {names} ] /DecodeParms {params}"
            yield f"/Filter {names} /DecodeParms [{params}]"
        if all(v[2] == "null" for v in chain):
            yield f"/DecodeParms null /Filter [{names}]"
            yield f"/Filter{names}" if len(chain) == 1 else f"/Filter[{names}]"


def packed(data, chain, fields=None, length=None):
    for v in reversed(chain):
        data = v[3](data)
    if fields is None:
        fields = next(spellings(chain)) if chain else ""
    return f"<< {fields} /Length {length or len(data)} >>\nstream\n".encode() + data + b"\nendstream"


def packed_file(chain):
    """All objects but the page's program are in one stream, and the table of the objects is another one."""
    page = b"/Type /Page /Parent 2 0 R /MediaBox [0 0 96 80] /Contents 4 0 R /Resources << >>"
    members = [b"/Type /Catalog /Pages 2 0 R", b"/Type /Pages /Kids [3 0 R] /Count 1", page]
    members = [b"<< " + v + b" >> " for v in members]
    index = b"".join(b"%d %d " % (i + 1, sum(map(len, members[:i]))) for i in range(len(members)))
    fields = next(spellings(chain))
    objects = [
        packed(b".2 .6 .8 rg 20 10 30 40 re f 1 0 0 rg 40 30 50 20 re f", []),
        packed(index + b"".join(members), chain, f"/Type /ObjStm /N 3 /First {len(index)} {fields}"),
    ]
    data, places = b"%PDF-1.7\n", []
    for i, v in enumerate(objects):
        places.append(len(data))
        data += b"%d 0 obj\n%s\nendobj\n" % (i + 4, v)
    rows = [(0, 0, 0), *((2, 5, i) for i in range(3)), *((1, at, 0) for at in (*places, len(data)))]
    table = b"".join(struct.pack(">BIB", *v) for v in rows)
    table = packed(table, chain, f"/Type /XRef /Size 7 /W [1 4 1] /Root 1 0 R {fields}")
    return data + b"6 0 obj\n%s\nendobj\nstartxref\n%d\n%%%%EOF" % (table, len(data))


PAGE = rb"""q .9 .95 1 rg 0 0 96 80 re f Q % a remark (not a string
q 1 0 0 1 4 4 cm .2 .4 .8 rg 0 0 m 30 2 l 12 26 l h 8 5 m 20 6 l 12 14 l h f* Q
q 2 w [ 5 2 1 2 ] 0 d 1 J .7 0 .2 RG 40 8 m 60 30 70 -10 90 20 c S Q
BT /F 14 Tf 1 0 .1 1 6 52 Tm (A\) b) Tj [ (c) -300 <6465> ] TJ ET
q 24 0 0 16 60 50 cm BI /W 3 /H 2 /CS /RGB /BPC 8 ID SAMPLES EI Q
q 50 30 20 20 re W n .1 .6 .3 rg 45 25 20 20 re f Q"""
PAGE = PAGE.replace(b"SAMPLES", b"\x10\x90\xf0\xff%()<>[]~>\x01\x60\x90\xc0\x80")
TOKENS = re.findall(rb"\((?:\\.|[^()])*\)|ID .*? EI|%[^\n]*\n|[^\s]+", PAGE, re.S)
FONT = ["<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]


# A picture of two by two blocks, and eight rows of four white pixels, five black ones and seven white ones.
JPEG = jpeg([(200, 90, 160), (60, 140, 100), (128, 128, 128), (240, 100, 140)], 2)
STRIPE = joined([(0b001, 3), (0b1011, 4), (0b0011, 4), (1, 1), *[(0b111, 3)] * 7, (1, 12), (1, 12)])


def figure(chain):
    """All else that a page can have from streams: its program, its objects from number 4 on, and its resources."""

    def item(data, fields, *codec):
        return packed(data, [*chain, *codec], f"{fields} {next(spellings([*chain, *codec]))}")

    def picture(data, w, h, bits, space, *codec):
        fields = f"/Subtype /Image /Width {w} /Height {h} /BitsPerComponent {bits} /ColorSpace {space}"
        return item(data, "/Type /XObject " + fields, *codec)

    def inline(data, w, h, bits, space, *codec):
        fields = list(spellings([*chain, *codec]))[-1].replace("/DecodeParms", "/DP").replace("/Filter", "/F")
        data = packed(data, [*chain, *codec], fields).split(b"stream\n", 1)[1][: -len(b"\nendstream")]
        return f"BI /W {w} /H {h} /BPC {bits} /CS /{space} {fields} ID ".encode() + data + b"\nEI"

    waves = bytes(128 + (37 * i * i + 11 * i) % 97 for i in range(12 * 10 * 3))
    corners = [(0, 0, 0), (0, 28, 0), (0, 0, 22), *((1 + i % 2, 3 * i + 2, 22 - i) for i in range(8))]
    cell = "/PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 7 6] /XStep 7 /YStep 6 /Resources << >>"
    objects = [
        picture(waves, 12, 10, 8, "/DeviceRGB /SMask 5 0 R"),
        picture(waves[:120], 12, 10, 8, "/DeviceGray"),
        item(waves[:48], ""),
        picture(waves[100:160], 12, 10, 4, "[/Indexed /DeviceRGB 15 6 0 R]"),
        picture(JPEG, 16, 16, 8, "/DeviceRGB", DCT),
        picture(STRIPE, 16, 8, 1, "/DeviceGray", FAX),
        item(waves[7:31], "/FunctionType 0 /Domain [0 1] /Range [0 1 0 1 0 1] /Size [8] /BitsPerSample 8"),
        item(b"".join(bytes([*v, 9 * i, 255 - 9 * i, 99]) for i, v in enumerate(corners)),
             "/ShadingType 4 /ColorSpace /DeviceRGB /BitsPerCoordinate 8 /BitsPerComponent 8 /BitsPerFlag 8 "
             "/Decode [0 255 0 255 0 1 0 1 0 1]"),
        item(b".8 .3 .1 rg 1 1 4 3 re f", cell),
        item(b"0 .4 .8 rg 0 0 28 22 re f 1 g 5 5 9 9 re f", "/Subtype /Form /BBox [0 0 28 22]"),
        item(b"{ add 2 div }", "/FunctionType 4 /Domain [0 1 0 1] /Range [0 1]"),
    ]
    resources = """/XObject << /A 4 0 R /B 7 0 R /C 8 0 R /D 9 0 R /E 13 0 R >> /Pattern << /P 12 0 R >> /Shading <<
        /S << /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 28 9] /Function 10 0 R /Extend [true true] >>
        /T << /ShadingType 1 /ColorSpace /DeviceGray /Matrix [20 0 0 18 0 0] /Function 14 0 R >> /M 11 0 R >>"""
    code = b"""q 28 0 0 22 2 2 cm /A Do Q q 28 0 0 22 34 2 cm /B Do Q q 28 0 0 22 66 2 cm /C Do Q
        q 28 0 0 22 2 28 cm /D Do Q q 34 28 28 22 re W n 1 0 0 1 34 28 cm /S sh Q q 1 0 0 1 66 28 cm /M sh Q
        q /Pattern cs /P scn 2 54 28 22 re f Q q 1 0 0 1 34 54 cm /E Do Q q 1 0 0 1 66 54 cm /T sh Q"""
    if CRYPT not in chain:
        small = [(waves[:72], 6, 4, 8, "RGB"), (JPEG, 16, 16, 8, "RGB", DCT), (STRIPE, 16, 8, 1, "G", FAX)]
        code += b"".join(b" q 9 0 0 7 %d 40 cm %s Q" % (4 + 11 * i, inline(*v)) for i, v in enumerate(small))
    return code, objects, resources


def long_page(n):
    """Text that Flate makes about half as long."""
    rng = random.Random(3)
    tokens = []
    for _ in range(n):
        x, y, w, h = rng.uniform(0, 90), rng.uniform(0, 75), rng.uniform(0.1, 3), rng.uniform(0.1, 3)
        tokens += f"{rng.random():.3f} {rng.random():.2f} .5 rg {x:.3f} {y:.3f} {w:.2f} {h:.2f} re f".encode().split()
    return tokens


def crowded_page(n):
    """Boxes on a sheet that covers all before it, then a path and a text object that are long, too. The boxes end
    between two pixels, since what a page shows within one depends on how many marks are painted at once."""
    rng = random.Random(4)

    def box(width, height):
        x, y, w, h = (rng.randrange(v) / 2 for v in (2 * width, 160, 6, 6))
        return f"{x} {y} {w + .5} {h + .5} re"

    marks = " ".join(f"{rng.random():.3f} {rng.random():.2f} .5 rg {box(90, 80)} f" for _ in range(n))
    boxes = " ".join(box(40, 80) for _ in range(n // 4))
    words = " ".join(f"{rng.randrange(-9, 9)} {rng.randrange(-9, 9)} Td ({rng.randrange(999)}) Tj" for _ in range(n // 10))
    text = f"1 g 0 0 96 80 re f {marks} .8 .1 .2 rg {boxes} f 0 .4 .1 rg BT /F 5 Tf 50 40 Td {words} ET"
    return text.encode().split()


def cut(tokens, places):
    places = [0, *sorted(places), len(tokens)]
    return [b" ".join(tokens[a:b]) for a, b in zip(places, places[1:])]


def main(binary):
    with tempfile.TemporaryDirectory(prefix="emipdf-packings-") as work:
        shown = count()

        def show(parts, pack, extra=(), times=1):
            next(shown)
            pdf = document(parts, FONT + list(extra), "/Font << /F 4 0 R >>", pack=pack, times=times)
            return render(work, binary, pdf, 192, 60)

        def plain(data):
            return packed(data, [])

        for name, tokens in (("small", TOKENS), ("long", long_page(15000))):
            rng = random.Random(len(tokens))
            want = show([b" ".join(tokens)], plain)
            assert want and len(set(want[2])) > 60, name
            for chain in CHAINS:
                whole = b" ".join(tokens)
                for fields in list(spellings(chain))[: 1 if name == "long" else None]:
                    assert show([whole], lambda data: packed(data, chain, fields)) == want, (name, fields)
            # As many streams as there are places to cut, all of one kind and mixed.
            for n in (2, 3, 40, 1000):
                places = rng.sample(range(1, len(tokens)), min(n, len(tokens)) - 1)
                for chains in ([[]], [[FLATE]], [[A85, FLATE]], [[A85]], [[], *CHAINS]):
                    kinds = random.Random(n)
                    parts = cut(tokens, places)
                    assert show(parts, lambda data: packed(data, kinds.choice(chains))) == want, (name, n, chains)
            # Most of it in one of them, some without a word, and one with a length that is written elsewhere.
            parts = cut(tokens, [1, 1, 2, 7, 7, 7, 20, len(tokens) - 3, len(tokens)])
            for chain in ([], [FLATE], [A85, FLATE]):
                assert show(parts, lambda data: packed(data, chain)) == want, (name, chain)
                size = len(packed(whole, chain, "").split(b"stream\n", 1)[1]) - len(b"\nendstream")
                assert show([whole], lambda data: packed(data, chain, length="5 0 R"), [str(size)]) == want, name
        want = show([PAGE], plain)
        # An entry that is null is none.
        for fields in ("/F null", "/Filter null /DecodeParms null /F null /FFilter null"):
            assert show([PAGE], lambda data: packed(data, [], fields)) == want, fields
        for i in range(1, len(TOKENS)):
            for chain in ([], [FLATE], [A85, FLATE]):
                assert show(cut(TOKENS, [i]), lambda data: packed(data, chain)) == want, (i, chain)
        for n in (8, 9, 40, 300):
            chain = ([RUN, FLATE, CRYPT] * n)[:n]
            assert show([PAGE], lambda data: packed(data, chain)) == want, f"{n} filters"
        # Streams of all kinds, and those that the file itself is made of.
        for some in (CHAINS, [v for v in CHAINS if CRYPT in v]):
            code, objects, resources = figure([] if some is CHAINS else [CRYPT])
            picture = render(work, binary, document(code, objects, resources), 192, 60)
            assert picture and len(set(picture[2])) > 200
            for chain in some:
                if some is CHAINS and CRYPT in chain:
                    continue
                next(shown)
                code, objects, resources = figure(chain)
                assert render(work, binary, document(code, objects, resources), 192, 60) == picture, spellings(chain)
        for chain in ([], [FLATE], [A85, FLATE], [LZW], *([v] * n for v in (RUN, FLATE) for n in (9, 20))):
            next(shown)
            out = render(work, binary, packed_file(chain), 96, 60)
            assert out and set(out[2]) == {0, 51, 153, 204, 255}, f"{len(chain)} filters around the objects"

        # So long that all threads decode it, however it is cut.
        crowd = crowded_page(20000)
        whole = show([b" ".join(crowd)], plain)
        for n, chains in (1, [[FLATE]]), (3, [[]]), (40, [[], [FLATE], [A85, FLATE]]), (1000, [[FLATE], []]):
            parts = cut(crowd, rng.sample(range(1, len(crowd)), n - 1))
            assert show(parts, lambda data: packed(data, rng.choice(chains)), times=100) == whole, (n, chains)

        # One stream that is named again and again, with a few words among millions of blanks.
        step, last = b"1 0 0 1 .3 .2 cm .8 .1 .2 rg 0 0 9 9 re f", b" 0 .4 .1 rg 4 4 2 2 re f"
        for behind, blanks in (b"", 64 << 20), (last, 1 << 20):
            steps = show([step + behind], plain, times=300)
            assert steps and len(set(steps[2])) > 2
            assert show([step + b" " * blanks + behind], lambda data: packed(data, [FLATE]), times=300) == steps, blanks

        # Blanks that fill more than half of the memory which a page may take.
        vast = runs(PAGE)[:-1] + b"\x81 " * (900 << 13) + b"\x80"
        assert show([PAGE], lambda _: packed(vast, [FLATE, FLATE], "/Filter [/Fl /Fl /RL]")) == want

        # So many that all threads read them, between two marks, in the midst of one, and where only a string or a
        # remark has what looks like the end of a mark in front of them.
        places = [(b" ".join(TOKENS[:i]), b" ".join(TOKENS[i:])) for i in (11, 13, 17, 29, 88, 89, 92, 112, 121, 134)]
        fill = b" 0 0 96 80 re f"
        places += [(PAGE + b" /T << /A (" + fill, fill + b") >> DP"), (PAGE + b" %" + fill, fill + b"\n")]
        for before, behind in places:
            wide = runs(before)[:-1] + b"\x81 " * (1 << 20) + runs(b" " + behind)
            assert show([PAGE], lambda _: packed(wide, [FLATE], "/Filter [/Fl /RL]")) == want, before[-30:]

        # Nothing is encrypted in a file without a password, whatever the name of the cipher is.
        named = packed(PAGE, [CRYPT, FLATE]).replace(b"/Identity", b"/Other")
        assert b"/Other" in named and show([PAGE], lambda _: named) == want

        def broken(old, new, chain):
            data = packed(PAGE, chain)
            assert old in data
            return show([PAGE], lambda _: data.replace(old, new, 1))

        for old, new, chain in (
            (b"~>", b"~ ", [A85]),
            (b"~>", b"!~>", [A85, FLATE]),
            (b"stream\n", b"stream\nuuuuu", [A85]),
            (b"stream\n", b"stream\nzz!z", [A85, FLATE]),
            (b">\nendstream", b" \nendstream", [HEX]),
            (b"stream\n", b"stream\nxy", [HEX, FLATE]),
            (b"\x80\nendstream", b"\x7f\nendstream", [RUN]),
            (b"/FlateDecode", b"/FleetDecode", [A85, FLATE]),
            (b"null", b"true", [A85, FLATE]),
        ):
            assert broken(old, new, chain) is None, (old, new)
        print(f"{next(shown)} pages with filters and cuts passed")


if __name__ == "__main__":
    main(sys.argv[1])
