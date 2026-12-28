#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""More than a million marks from a few forms, corners of a line, and saved states."""

import sys
import tempfile
from pdfwriter import document, render, stream

SIDE = 512
FONT = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"


def chain(levels, call, leaf, first):
    """Each form calls the next one several times. The last one has the marks. first: its object number."""
    for i in range(levels + 1):
        resources = f"/XObject << /X {first + i + 1} 0 R >> /Font << /F 4 0 R >>"
        form = f"/Type /XObject /Subtype /Form /BBox [0 0 {SIDE} {SIDE}] /Resources << {resources} >>"
        yield stream(call if i < levels else leaf, form)


def draw(work, binary, code, forms=()):
    pdf = document(code, [FONT, *forms], "/XObject << /X 5 0 R >>", (SIDE, SIDE))
    _, _, rgb = render(work, binary, pdf, SIDE, 120)
    return [rgb[y : y + 3 * SIDE] for y in range(0, len(rgb), 3 * SIDE)]


def main(binary):
    white, black, red, green = b"\xff\xff\xff", b"\0\0\0", b"\xff\0\0", b"\0\xff\0"
    with tempfile.TemporaryDirectory() as work:
        # Quarters of quarters, down to one pixel, each time with four triangles below a square.
        quarters = " ".join(f"q .5 0 0 .5 {x} {y} cm /X Do Q" for x in (0, SIDE // 2) for y in (0, SIDE // 2))
        corners = "0 0", f"{SIDE} 0", f"{SIDE} {SIDE}", f"0 {SIDE}"
        leaf = " ".join(f"0 {i % 2} 1 rg {corners[i]} m {corners[i - 1]} l {corners[i - 2]} l f" for i in range(4))
        leaf += f" 1 0 0 rg 0 0 {SIDE} {SIDE} re f"
        rows = draw(work, binary, "/X Do 0 1 0 rg 250 250 12 12 re f", chain(9, quarters, leaf, 5))
        assert rows == [red * SIDE] * 250 + [red * 250 + green * 12 + red * 250] * 12 + [red * SIDE] * 250
        # The same page again and again, each time on fresh white.
        words = " ".join(f"1 0 0 1 9 {y} Tm (Forms in forms in forms in forms) Tj" for y in range(9, 500, 60))
        leaf = f"1 g 0 0 {SIDE} {SIDE} re f 0 g BT /F 30 Tf {words} ET"
        once, often = (draw(work, binary, "/X Do", chain(n, "/X Do /X Do", leaf, 5)) for n in (0, 12))
        assert once == often and any(row != white * SIDE for row in once)
        # A line that trembles a little along every fourth row, with round corners.
        steps = [(f"{x / 12:.3f}", (x % 2 - 0.5) / 50) for x in range(12 * SIDE + 1)]
        lines = (f"0 {y} m " + " ".join(f"{x} {y + up:.4f} l" for x, up in steps) for y in (i + 0.5 for i in range(0, SIDE, 4)))
        rows = draw(work, binary, "1 w 1 j " + " ".join(lines) + " S")
        assert all(max(row) < 5 if y % 4 == 3 else min(row) > 250 for y, row in enumerate(rows))
        # Dots that are stroked and filled in turns, each for the most part on the one before.
        dots = [(x, y) for y in range(200, 5000, 20) for x in range(200, 48200, 12)]
        round_, square = "{0} {1} m {0} {1} l S", "{2} {3} m {2} {5} l {4} {5} l {4} {3} l h f"
        marks = " ".join(
            (square if i // 500 % 2 else round_).format(x, y, x - 19, y - 19, x + 19, y + 19)
            for i, (x, y) in enumerate(dots)
        )
        code = ".01 0 0 .01 0 0 cm 0 0 51200 51200 re W n 1 J 38 w 0 1 0 rg 0 1 0 RG " + marks
        rows = [row[: 3 * 481] for row in draw(work, binary, code)]
        assert rows[:462] == [white * 481] * 462
        assert all(max(row[9::3]) < 40 and min(row[10::3]) == 255 for row in rows[462:510])
        # Small triangles, then large ones: each hides the page from a column of its own on.
        triangle = "{} {} {} rg 0 0 m {} 0 l 0 {} l f 1 0 0 1 1 0 cm\n"
        back = f"1 0 0 1 -{SIDE} 0 cm\n"
        colours = [(i % 2, i // 2 % 2, i // 4 % 2) for i in range(SIDE)]
        small, large = (back + "".join(triangle.format(*c, size, size) for c in colours) for size in (1, 1100))
        rows = draw(work, binary, f"1 0 0 1 {SIDE} 0 cm " + 2 * small + 45 * large)
        assert rows == [bytes(255 * v for colour in colours for v in colour)] * SIDE
        # States that are saved in each other: a million times the same, and as many as differ.
        steps = "q 1 0 0 1 .001 0 cm q q " * 100000
        code = "0 1 0 rg " + "q " * 1000000 + steps + "0 0 100 512 re f " + "Q " * 150000 + "1 0 0 rg 0 0 100 512 re f "
        rows = draw(work, binary, code + "Q " * 1150000 + "0 0 50 512 re f Q 0 0 1 rg 0 0 9 512 re f")
        assert rows == [b"\0\0\xff" * 9 + green * 41 + red * 100 + green * 50 + white * 312] * SIDE
    print("Pages with more than a million marks, corners or states passed")


if __name__ == "__main__":
    main(sys.argv[1])
