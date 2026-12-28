#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A page is the same whatever filters its streams have and into however many
streams its contents are cut. A code that is not complete is refused.

    python3 test/packings.py build/native
"""

from base64 import a85encode
from itertools import count
from pdfwriter import document, render
import random
import re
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


def lzw(data, early=1):
    """Code 256 empties the table, 257 is the end, and 258 the first string."""
    codes, table, width, word = [(256, 9)], {}, 9, b""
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
    codes.append((257, width + (258 + len(table) + early == 1 << width)))
    bits = "".join(f"{code:0{size}b}" for code, size in codes)
    bits += "0" * (-len(bits) % 8)
    return int(bits, 2).to_bytes(len(bits) // 8, "big")


def rows(data):
    """Each row is written as the difference to the one before (predictor 12)."""
    data += b" " * (-len(data) % 23)
    above, out = bytes(23), bytearray()
    for i in range(0, len(data), 23):
        row = data[i : i + 23]
        out += b"\2" + bytes((a - b) & 255 for a, b in zip(row, above))
        above = row
    return bytes(out)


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
]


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
            yield f"/Filter[{names}]" if len(chain) > 1 else f"/Filter{names}"


def packed(data, chain, fields=None, length=None):
    for v in reversed(chain):
        data = v[3](data)
    if fields is None:
        fields = next(spellings(chain)) if chain else ""
    return f"<< {fields} /Length {length or len(data)} >>\nstream\n".encode() + data + b"\nendstream"


PAGE = rb"""q .9 .95 1 rg 0 0 96 80 re f Q % a remark (not a string
q 1 0 0 1 4 4 cm .2 .4 .8 rg 0 0 m 30 2 l 12 26 l h 8 5 m 20 6 l 12 14 l h f* Q
q 2 w [ 5 2 1 2 ] 0 d 1 J .7 0 .2 RG 40 8 m 60 30 70 -10 90 20 c S Q
BT /F 14 Tf 1 0 .1 1 6 52 Tm (A\) b) Tj [ (c) -300 <6465> ] TJ ET
q 24 0 0 16 60 50 cm BI /W 3 /H 2 /CS /RGB /BPC 8 ID SAMPLES EI Q
q 50 30 20 20 re W n .1 .6 .3 rg 45 25 20 20 re f Q"""
PAGE = PAGE.replace(b"SAMPLES", b"\x10\x90\xf0\xff%()<>[]~>\x01\x60\x90\xc0\x80")
TOKENS = re.findall(rb"\((?:\\.|[^()])*\)|ID .*? EI|%[^\n]*\n|[^\s]+", PAGE, re.S)
FONT = ["<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]


def long_page(n):
    """Text that Flate makes about half as long."""
    rng = random.Random(3)
    tokens = []
    for _ in range(n):
        x, y, w, h = rng.uniform(0, 90), rng.uniform(0, 75), rng.uniform(0.1, 3), rng.uniform(0.1, 3)
        tokens += f"{rng.random():.3f} {rng.random():.2f} .5 rg {x:.3f} {y:.3f} {w:.2f} {h:.2f} re f".encode().split()
    return tokens


def cut(tokens, places):
    places = [0, *sorted(places), len(tokens)]
    return [b" ".join(tokens[a:b]) for a, b in zip(places, places[1:])]


def main(binary):
    with tempfile.TemporaryDirectory(prefix="emipdf-packings-") as work:
        shown = count()

        def show(parts, pack, extra=()):
            next(shown)
            return render(work, binary, document(parts, FONT + list(extra), "/Font << /F 4 0 R >>", pack=pack), 192)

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
        for i in range(1, len(TOKENS)):
            for chain in ([], [FLATE], [A85, FLATE]):
                assert show(cut(TOKENS, [i]), lambda data: packed(data, chain)) == show([PAGE], plain), (i, chain)

        # Blanks that fill more than half of the memory which a page may take.
        vast = runs(PAGE)[:-1] + b"\x81 " * (900 << 13) + b"\x80"
        assert show([PAGE], lambda _: packed(vast, [FLATE, FLATE], "/Filter [/Fl /Fl /RL]")) == show([PAGE], plain)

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
            (b"/Identity", b"/Identify", [CRYPT, FLATE]),
            (b"/FlateDecode", b"/FleetDecode", [A85, FLATE]),
            (b"null", b"true", [A85, FLATE]),
        ):
            assert broken(old, new, chain) is None, (old, new)
        print(f"{next(shown)} pages with filters and cuts passed")


if __name__ == "__main__":
    main(sys.argv[1])
