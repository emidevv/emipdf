#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lines through many points. One that is so long that it is read and painted in pieces looks like
one that is painted as a whole, with its joins and dashes. What follows a closed subpath begins
another one, without a move as with one."""

from pathlib import Path
import random
import sys
import tempfile
from pdfwriter import document, render

SIDE = 200
PENS = [
    "0 w", ".3 w", "1 w 1 J 1 j", "4 w 2 J", "3 w 2 j", "9 w 1 M", "/half gs 3 w 1 J 1 j",
    "0 w [3] 0 d", "2 w [6 3 1 2] 1 d", ".7 w [2 3 1] 0 d 1 J", "5 w [4 8] 3 d 2 J 1 j",
]


def number(v):
    return f"{v:.3f}".rstrip("0").rstrip(".")


def draw(work, binary, lines):
    pdf = document("\n".join(lines), (), "/ExtGState << /half << /CA .4 >> >>", (SIDE, SIDE))
    out = render(work, binary, pdf, SIDE)
    assert out, lines[0]
    return out[2]


def differ(a, b):
    off = [abs(x - y) for x, y in zip(a, b)]
    return sum(off) / len(off), max(off)


def closed(work, binary):
    for pen in PENS:
        head = f"{pen} .8 0 .3 RG 40 40 m 120 40 l 120 120 l h"
        ends = ["40 160 l 160 160 l S", "40 90 20 160 160 160 c s", "h 160 160 l h 30 90 l S"]
        same = ["40 40 m 40 160 l 160 160 l S", "40 40 m 40 90 20 160 160 160 c h S",
                "40 40 m 160 160 l h 40 40 m 30 90 l S"]
        for a, b in zip(ends, same):
            assert differ(draw(work, binary, [head, a]), draw(work, binary, [head, b])) == (0, 0), (pen, a)


def wander(r, kind):
    """A line over the page that begins and ends below and left of it."""
    out, x, y, dx, dy = ["-30 -30 l"], SIDE / 2, SIDE / 2, 0, 9
    for i in range(1500):
        before = x, y, dx, dy
        dx, dy = r.gauss(0, 9), r.gauss(0, 9)
        x, y = min(SIDE, max(0, x + dx)), min(SIDE, max(0, y + dy))
        if kind != "curves":
            out.append(f"{number(x)} {number(y)} l")
        elif i % 3 == 0:
            dx, dy = r.gauss(0, 9), r.gauss(0, 9)
            v = before[0] + before[2], before[1] + before[3], x - dx, y - dy, x, y
            out.append(" ".join(map(number, v)) + " c")
        if kind != "lines" and i % 45 == 0:
            out[-1] += r.choice((" h", " 20 30 m", " 9 9 4 7 re", " 30 40 m h", " 50 60 m 50 60 l"))
            dx, dy = 0, 9
    return out + ["-30 -30 l"]


def long_lines(work, binary):
    r = random.Random(2)
    unseen = [f"{-30 - 12 * (i % 9 + 1)} -30 l\n-30 -30 l" for i in range(1400)]
    for pen in PENS:
        for kind in ("lines", "curves", "parts"):
            head, seen, end = f"{pen} .8 0 .3 RG -30 -30 m", wander(r, kind), r.choice("Ss")
            few = draw(work, binary, [head, *seen, end])
            many = draw(work, binary, [head, *unseen, *seen, *unseen * 36, end])
            mean, most = differ(few, many)
            # Chords lie elsewhere on a curve, and its dashes with them.
            assert mean < (3 if kind == "curves" else 0.4) and (kind == "curves" or most < 60), (pen, kind, mean, most)


def fine_lines(work, binary):
    # Many of them in each pixel, across the page: together they are as dark as they have area.
    for width, gap in ((0.02, 0.1), (0.05, 0.1), (0.1, 0.5)):
        for rise in (0, 3):
            ends = [(i * gap, i * gap + rise) for i in range(round(SIDE / gap))]
            path = "".join(f"0 {a:.2f} m {SIDE} {b:.2f} l{' ' * (1300000 // len(ends))}" for a, b in ends)
            out = draw(work, binary, [f"{width} w {path} S"])
            inside = out[3 * SIDE * 20 : -3 * SIDE * 20]
            dark = 1 - sum(inside) / (255 * len(inside))
            assert abs(dark - width / gap) < 0.02, (width, gap, rise, dark)


def round_pens(work, binary):
    # Long connected lines and short dots share a pen. Only the long strokes
    # should gain contrast. The same must hold for a single or a split path.
    for width in (.04, .19, .21, .36, .48):
        for axis in (True, False):
            seq = [f"16 {y} m 142 {y + 2} l 180 {y + 2} l" if axis
                   else f"{y} 16 m {y + 2} 142 l {y + 2} 180 l" for y in range(20, 181, 8)]
            dots = "22 15 m 22.125 15.25 l S 39 11 m 39 11 l S"
            for gap in (" ", " S "):
                strokes = gap.join(seq) + " S"
                def paint(w):
                    return draw(work, binary, [f"1 J 1 j {w} w {strokes} {width} w {dots}"])
                assert paint(width) == paint(.5), (width, axis, gap)

    # The subpaths of a single, close hatch must keep their measured area.
    lines = " ".join(f"2 {i / 10:.1f} m 198 {i / 10:.1f} l" for i in range(2000))
    for caps in ("0 J 0 j", "1 J 1 j"):
        arr = draw(work, binary, [f"{caps} .02 w {lines} S"])
        interior = arr[3 * SIDE * 20 : -3 * SIDE * 20]
        coverage = 1 - sum(interior) / (255 * len(interior))
        assert abs(coverage - .196) < .02, (caps, coverage)


def many_corners(work, binary):
    # The outline of a line of boxes has millions of edges, that of each row of them only some thousands.
    side, n = 1000, 316
    boxes = []
    for i in range(n * n):
        x, y, d = (i % n + 0.2) * side / n, (i // n + 0.2) * side / n, 0.6 * side / n
        boxes.append(f"{x:.2f} {y:.2f} m {x + d:.2f} {y:.2f} l {x + d:.2f} {y + d:.2f} l {x:.2f} {y + d:.2f} l h")
    seen = []
    for size in (n * n, n):
        code = " ".join(" ".join(boxes[i : i + size]) + " S" for i in range(0, n * n, size))
        pdf = document(f"/mixed gs 1 j .9 w .5 .8 .2 RG {code}", (), "/ExtGState << /mixed << /BM /Multiply >> >>", (side, side))
        out = render(work, binary, pdf, side)
        assert out, f"{size} boxes with round corners in a line"
        seen.append(out[2])
    mean, most = differ(*seen)
    assert mean < 2 and most < 24, (mean, most)


def check(binary):
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        closed(work, binary)
        long_lines(work, binary)
        fine_lines(work, binary)
        round_pens(work, binary)
        many_corners(work, binary)
    print("Long lines look like short ones, and closed subpaths end")


if __name__ == "__main__":
    check(sys.argv[1])
