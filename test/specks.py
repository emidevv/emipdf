#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Marks far smaller than a pixel. Together they have to take the area that they have."""

from math import hypot, pi
from pathlib import Path
import sys
import tempfile
from pdfwriter import document, render

SIDE = 24  # of a square full of marks, in pixels


def grid(step):
    n = round(SIDE / step)
    return [(4 + (i + 0.5) * SIDE / n, 4 + (j + 0.5) * SIDE / n) for j in range(n) for i in range(n)]


def ink(work, binary, code):
    """How much of the square is black, but for its rim."""
    out = render(work, binary, document(code, size=(32, 32)), 32)
    assert out, code[:80]
    rows = range(6, 26)
    return 1 - sum(out[2][3 * (32 * y + x)] for y in rows for x in rows) / (255 * len(rows) ** 2)


def boxes(step, width, rows, blank=" "):
    """Outlines of boxes all over the square, so many rows of them in each path."""
    n = round(SIDE / step)
    row = [
        " ".join(f"{x:.4f} {y:.4f} {0.7 * step:.4f} {0.7 * step:.4f}{blank}re" for x in edges)
        for edges in [[4 + (i + 0.15) * step for i in range(n)]]
        for y in edges
    ]
    return f"{width} w " + " ".join(" ".join(row[i : i + rows]) + " S" for i in range(0, n, rows))


def near(value, right, what):
    assert abs(value - right) < 0.02, f"{what}: {value:.3f}, not {right:.3f}"


def check(binary):
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        for w in (0.05, 0.1, 0.19, 0.3):
            places = grid(1.3 * w)
            area = pi / 4 * w * w * len(places) / SIDE**2
            dots = [f"{x:.5f} {y:.5f} m {x:.5f} {y:.5f} l" for x, y in places]
            for code in (" S ".join(dots), " ".join(dots)):
                near(ink(work, binary, f"1 J {w} w {code} S"), area, f"{w} wide")

        # A line that is long enough to be seen stays visible, also if dots share its path.
        dots = " ".join(f"{x} {y} m {x} {y} l" for x, y in grid(0.5))
        lines = " ".join(f"4 {y} m 28 {y + 1} l" for y in range(3, 28, 3))
        thin = ink(work, binary, "1 J .05 w " + lines + " S")
        assert 0.18 < thin * 3 / hypot(1, 1 / 24) < 0.22, thin
        both = ink(work, binary, "1 J .05 w " + dots + " " + lines + " S")
        near(both, thin + pi / 4 * 0.05**2 / 0.25, "dots and lines")
        pieces = " ".join(
            f"{4 + k} {y + k / 32} m {5 + k} {y + (k + 1) / 32} l" for y in range(3, 28, 3) for k in range(24)
        )
        near(ink(work, binary, ".05 w " + pieces + " S"), thin, "lines in pieces")

        # Unless they are so close to each other that nobody can see one of them. That
        # does not depend on how many share a path or on how long its text is.
        for step, width, wide in ((0.6, 0.04, 0.04), (1.2, 0.08, 0.08), (4, 0.05, 0.2)):
            for rows, blank in ((1, " "), (3, " "), (99, " "), (99, " " * 999)):
                value = ink(work, binary, boxes(step, width, rows, blank))
                near(value, 4 * 0.7 * wide / step, f"boxes {step} apart, {rows} rows")
    print("Specks take the area that they have")


if __name__ == "__main__":
    check(sys.argv[1])
