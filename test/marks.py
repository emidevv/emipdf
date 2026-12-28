#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Many marks smaller than a pixel in one path or in paths of their own: what they cover in all."""

from pathlib import Path
from math import cos, pi, sin
import sys
import tempfile
from pdfwriter import document, render

SIDE = 200


def cover(work, binary, code, box=(20, 20, 160, 160), side=SIDE):
    """How much of a part of the page is black, 0 to 1."""
    out = render(Path(work), binary, document(code, size=(SIDE, SIDE)), side)
    assert out, code[:60]
    x, y, w, h = (v * side // SIDE for v in box)
    rows = (out[2][3 * ((side - 1 - j) * side + x) : 3 * ((side - 1 - j) * side + x + w)] for j in range(y, y + h))
    return 1 - sum(map(sum, rows)) / (255 * 3 * w * h)


def grid(n, step, mark, op, one):
    """n by n marks from (20,20) on, in one path or each in its own."""
    marks = [mark(20 + i * step, 20 + j * step) for i in range(n) for j in range(n)]
    return " ".join(marks) + " " + op if one else " ".join(v + " " + op for v in marks)


def bow(s):
    return lambda x, y: f"{x} {y} m {x + s} {y + s} l {x + s} {y} l {x} {y + s} l h"


def star(r):
    at = [(r + r * sin(0.8 * pi * i), r + r * cos(0.8 * pi * i)) for i in range(5)]
    return lambda x, y: " ".join(f"{x + a:.5f} {y + b:.5f} {'l' if i else 'm'}" for i, (a, b) in enumerate(at)) + " h"


def square(s):
    return lambda x, y: f"{x:.5f} {y:.5f} {s} {s} re"


def check(binary):
    # A star of radius 1 takes 1.12257, and its middle 0.36327.
    n = 0
    with tempfile.TemporaryDirectory() as work:
        for one in (True, False):
            for op in ("f", "f*"):
                for s in (0.4, 0.8, 1.7):
                    n += 1
                    got = cover(work, binary, grid(80, 2, bow(s), op, one))
                    assert abs(got - s * s / 8) < 0.004, ("bow tie", s, op, one, got)
                for r in (0.3, 0.9):
                    n += 1
                    want = (1.12257 - (0.36327 if op == "f*" else 0)) * r * r / 4
                    got = cover(work, binary, grid(80, 2, star(r), op, one))
                    assert abs(got - want) < 0.004, ("star", r, op, one, got)
        # Side by side, on each other, and with gaps. At another size they begin anywhere in a pixel.
        for s, step, times, want in ((0.05, 0.05, 1, 1), (0.06, 0.075, 1, 0.64), (0.05, 0.1, 9, 0.25)):
            for side in (SIDE, 317):
                n += 1
                box = (22, 22, 14, 14)
                code = grid(int(18 / step), step, square(s), "", True) * times + " f"
                got = cover(work, binary, code, box, side)
                assert abs(got - want) < 0.03, ("squares", s, step, times, side, got)
    print(f"{n} pages of tiny marks cover what they should")


if __name__ == "__main__":
    check(sys.argv[1])
