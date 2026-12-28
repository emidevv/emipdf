#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Each diagonal of a square, with short flag bits and either reuse code. Stacked lattices, thousands of patches,
and one that is much larger than all others."""

import struct
import sys
import tempfile
from pathlib import Path
from pdfwriter import document, render, stream


def fixture(bits, flag):
    def entry(code, x, y):
        # One scalar for R=x, G=x*x, B=1-x. Padding is not data.
        n = code << 24 | x << 16 | y << 8 | x
        return (n << (8 - bits)).to_bytes(4, "big")

    a, b, c = (0, 0), (255, 0), (0, 255)
    if flag == 2:
        a, b = b, a
    data = entry(0, *a) + entry(0, *b) + entry(0, *c) + entry(flag, 255, 255)
    mesh = stream(
        data,
        "/ShadingType 4 /ColorSpace /DeviceRGB /Decode [0 16 0 16 0 1] "
        f"/BitsPerFlag {bits} /BitsPerCoordinate 8 /BitsPerComponent 8 /Function 5 0 R",
    )
    fn = stream("{ dup dup mul 1 2 index sub }", "/FunctionType 4 /Domain [0 1] /Range [0 1 0 1 0 1]")
    return document("/S sh", [mesh, fn], "/Shading << /S 4 0 R >>", size=(16, 16))


def stacked(prefix=""):
    def layer(color):
        data = b"".join(bytes((x, y, *color)) for y in (0, 255) for x in (0, 255))
        return stream(
            data,
            "/ShadingType 5 /ColorSpace /DeviceRGB /VerticesPerRow 2 "
            "/Decode [0 16 0 16 0 1 0 1 0 1] /BitsPerCoordinate 8 /BitsPerComponent 8",
        )

    resources = "/Shading << /R 4 0 R /B 5 0 R >> /ExtGState << /M << /BM /Multiply /ca .5 >> >>"
    return document(prefix + "/M gs /R sh /B sh", [layer((255, 0, 0)), layer((0, 0, 255))], resources, size=(16, 16))


def folded(n=9000):
    """Bow ties as wide as the page, each of which needs thousands of cells to follow its twist"""
    border = (0, 0), (0, 1), (0, 2), (0, 3), (1, 3), (2, 3), (3, 3), (3, 2), (3, 1), (3, 0), (2, 0), (1, 0)
    inner = (1, 1), (1, 2), (2, 2), (2, 1)
    data = bytearray()
    for i in range(n):
        data += b"\0"
        for u, v in border + inner:
            x, y = (u * (3 - v) + (3 - u) * v) / 9, (798 * i / (n - 1) + 2 * v / 3) / 800
            data += struct.pack(">HH", round(65535 * x), round(65535 * y))
        data += bytes((40, 120, 200)) * 4
    mesh = stream(
        data,
        "/ShadingType 7 /ColorSpace /DeviceRGB /Decode [0 800 0 800 0 1 0 1 0 1] "
        "/BitsPerFlag 8 /BitsPerCoordinate 16 /BitsPerComponent 8",
    )
    return document("/S sh", [mesh], "/Shading << /S 4 0 R >>", size=(800, 800))


def beside(n):
    """A patch as large as the page, with bent sides and a colour for each corner, and n small ones beside the page"""

    def patch(x, y, size, colors):
        border = (0, 0), (-1, 1), (1, 2), (0, 3), (1, 4), (2, 2), (3, 3), (4, 2), (2, 1), (3, 0), (2, -1), (1, 1)
        places = [(x + size * u / 3, y + size * v / 3) for u, v in border]
        data = b"".join(struct.pack(">HH", round(65535 * a / 1000), round(65535 * b / 1000)) for a, b in places)
        return b"\0" + data + bytes(colors)

    data = patch(100, 100, 200, (255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0)) + n * patch(900, 900, 9, 12 * [9])
    mesh = stream(
        data,
        "/ShadingType 6 /ColorSpace /DeviceRGB /Decode [0 1000 0 1000 0 1 0 1 0 1] "
        "/BitsPerFlag 8 /BitsPerCoordinate 16 /BitsPerComponent 8",
    )
    return document("/S sh", [mesh], "/Shading << /S 4 0 R >>", size=(400, 400))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        for bits in (2, 4, 8):
            for flag in (1, 2):
                out = render(Path(work), sys.argv[1], fixture(bits, flag), 16)
                assert out, (bits, flag)
                for j, q in enumerate(out[2]):
                    x = (j // 3 % 16 + 0.5) / 16
                    expected = 255 * (x, x * x + 1 / (12 * 16**2), 1 - x)[j % 3]
                    assert abs(q - expected) < 1, (bits, flag, j, q, expected)
        out = render(Path(work), sys.argv[1], stacked(), 16)
        assert out and out[2] == bytes((128, 64, 128)) * 256
        out = render(Path(work), sys.argv[1], stacked("0 1 0 rg 0 0 8 16 re f "), 16)
        assert out and out[2] == (bytes((0, 64, 0)) * 8 + bytes((128, 64, 128)) * 8) * 16
        print("Two semitransparent lattice meshes multiplied on a transparent page passed")
        out = render(Path(work), sys.argv[1], folded(), 800)
        assert out
        for y in range(3, 797):
            assert out[2][2400 * y + 300 : 2400 * y + 2100] == bytes((40, 120, 200)) * 600, y
        print("9000 patches that fold passed")
        alone, among = (render(Path(work), sys.argv[1], beside(n), 400) for n in (0, 1000000))
        assert alone and alone == among
        print("A large patch among a million small ones passed")
    print("Both triangle reuse flags at all three flag widths passed")
