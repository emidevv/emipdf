#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Each diagonal of a square, with short flag bits and either reuse code."""

import tempfile
import sys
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
    print("Both triangle reuse flags at all three flag widths passed")
