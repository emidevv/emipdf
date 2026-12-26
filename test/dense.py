#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Many concurrently active long edges, drawn as both fills and strokes."""

from pathlib import Path
import sys
import tempfile
from pdfwriter import document, render


def mixed(work, binary):
    # The strips cover half of every column. On one side a positive
    # outline adds ink except in its hole. An oppositely wound rectangle
    # on the other side instead cancels just the ink in the strips.
    strips = " ".join(f"{i / 32:.6f} 0 .015625 64 re" for i in range(64 * 32))
    arch = "8 8 m 40 8 l 40 40 l 40 60 8 60 8 40 c 8 8 l 4 4 l 1 4 l 0 1 l 1 4 l 4 4 l 8 8 l h 16 32 12 -16 re"
    crop = "0 0 64 64 re 48 40 10 10 re W* n 1 g 0 0 64 64 re f 0 g "
    for reverse in (False, True):
        code = crop + strips + " " + arch + (" 44 28 16 -16 re" if reverse else "") + " f"
        out = render(Path(work), binary, document(code, size=(64, 64)), 64)
        assert out
        for x, y, level in ((2, 22, 128), (12, 26, 0), (20, 21, 128), (24, 49, 0), (52, 21, 128), (52, 45, 255)):
            k = 3 * ((63 - y) * 64 + x)
            assert max(abs(c - level) for c in out[2][k : k + 3]) <= 1, (reverse, x, y)


def check(binary):
    w, h = 600, 80
    rects = " ".join(f"{i}.375 0 .25 {h} re" for i in range(w))
    lines = " ".join(f"{i}.5 0 m {i}.5 {h} l" for i in range(w))
    with tempfile.TemporaryDirectory() as work:
        mixed(work, binary)
        for commands in (rects + " f", rects + " f*", ".25 w " + lines + " S"):
            out = render(Path(work), binary, document(commands, size=(w, h)), w)
            assert out and out[2] == bytes([191]) * 3 * w * h

        # Two nested sets of strips in one nonzero fill. The wider set
        # covers half of each pixel, independently of the order.
        def strips(side, width):
            return " ".join(f"{(i + 0.5) / 16 - width / 2:.9f} 0 {width:.9f} {side} re" for i in range(side * 16))

        for side in (16, 64):
            thin, wide = strips(side, 1 / 128), strips(side, 1 / 32)
            for a, b in ((thin, wide), (wide, thin)):
                pdf = document(a + " " + b + " f", size=(side, side))
                out = render(Path(work), binary, pdf, side)
                assert out and out[2] == bytes([128]) * 3 * side * side
    print("144,000 pixels with 1,200 concurrent edges matched exact coverage")


if __name__ == "__main__":
    check(sys.argv[1])
