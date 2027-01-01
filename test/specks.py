#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Marks far smaller than a pixel. Together they have to take the area that they have, and where they
lie on each other to hide what is under them."""

from math import exp, hypot, pi
from pathlib import Path
import random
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


def boxes(step, width, rows, blank=" ", mixed=False):
    """Outlines of boxes all over the square, so many rows of them in each path."""
    places = [4 + (i + 0.15) * step for i in range(round(SIDE / step))]
    code = f"{width} w"
    for i in range(0, len(places), rows):
        path = [f"{x:.4f} {y:.4f} {0.7 * step:.4f} {0.7 * step:.4f}{blank}re" for y in places[i : i + rows] for x in places]
        if mixed:
            random.Random(i).shuffle(path)
        code += " " + " ".join(path) + " S"
    return code


def crowd(work, binary, w, shape, area):
    """Specks at random places that cover a square twice, with an operator between them."""
    r = random.Random(4)
    side, times = 8, 2
    code = [f"1 J {w} w"]
    for _ in range(int(times * side**2 / area)):
        x, y = r.uniform(12, 12 + side), r.uniform(12, 12 + side)
        code.append("0 g " + shape(x, y))
    out = render(work, binary, document("\n".join(code), size=(32, 32)), 32)
    inside = range(13, 11 + side)
    white = sum(out[2][3 * (32 * (31 - y) + x)] for y in inside for x in inside) / (255 * len(inside) ** 2)
    near(1 - white, 1 - exp(-times), f"many {code[1]}")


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

        # Every point inside a square of this grid is at most sqrt(2) / 2 steps from
        # a centre. Round caps with a radius of .75 steps leave no white between them.
        for step in (0.25, 0.5):
            disks = " ".join(f"{x} {y} m {x} {y} l S" for x, y in grid(step))
            value = ink(work, binary, f"1 J {1.5 * step} w {disks}")
            assert value > 0.995, (step, value)

        w = 0.06
        crowd(work, binary, w, lambda x, y: f"{x:.4f} {y:.4f} m {x:.4f} {y:.4f} l S", pi / 4 * w * w)
        crowd(work, binary, w, lambda x, y: f"{x:.4f} {y:.4f} {w} {w} re f", w * w)
        crowd(work, binary, w, lambda x, y: f"{x:.4f} {y:.4f} m {x + w:.4f} {y} l {x} {y + w:.4f} l f", w * w / 2)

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

        # Unless they are so close to each other that nobody can see one of them. That does
        # not depend on their order, on how many share a path or on how long its text is.
        for step, width, wide in ((0.6, 0.04, 0.04), (1.2, 0.08, 0.08), (4, 0.05, 0.2)):
            for rows, blank in ((2, " "), (3, " "), (99, " "), (99, " " * 999)):
                for mixed in (False, True):
                    value = ink(work, binary, boxes(step, width, rows, blank, mixed))
                    near(value, 4 * 0.7 * wide / step, f"boxes {step} apart, {rows} rows")

        # A few that meet, touch or lie on each other are seen like one by itself.
        for shape, length in (
            ("4 4 m 4 28 l 4 4 m 28 4 l", 48),
            ("4 4 m 28 4 l 4 4 m 4 28 l 28 4 m 28 28 l 4 28 m 28 28 l", 96),
            ("4 4 24 12 re 4 16 24 12 re", 120),
            ("4 4 24 24 re 28 4 m", 96),
            ("0 0 m 4 4 24 24 re", 96),
            ("4 8 m 28 8 l h 4 24 24 0 re", 48),
            ("4 8 m 28 8 l 4 8.5 m 28 8.5 l", 48),
            (" ".join(f"4 {y} m 28 {y} l" for y in (4, 4.5, 8, 12, 16, 20, 24, 28)), 192),
        ):
            out = render(work, binary, document(f".05 w {shape} S", size=(32, 32)), 32)
            dark = 32**2 - sum(out[2]) / (3 * 255)
            assert abs(dark / length - 0.2) < 0.01, f"{shape}: {dark / length:.3f}"

        # What comes before close ones does not matter either.
        rows = [f"4 {4 + 0.3 * i:.4f} m 28 {4 + 0.3 * i:.4f} l" for i in range(80)]
        lines = " ".join(" ".join(rows[i : i + 8]) + " S" for i in range(0, 80, 8))
        for before in ("", "1 g " + "0 0 1 1 re f " * 90000):
            near(ink(work, binary, f"{before} 0 G .04 w {lines}"), 0.04 / 0.3, "lines .3 apart")

        # The hatching of a plan has to be seen, in one path and line by line.
        rows = [f"{x:.3f} 0 m {x + 32:.3f} 32 l" for x in (0.7 * 2**0.5 * i - 32 for i in range(65))]
        for lines in (" ".join(rows) + " S", " S ".join(rows) + " S"):
            near(ink(work, binary, f".05 w {lines}"), 0.2 / 0.7, "hatching")
    print("Specks take the area that they have")


if __name__ == "__main__":
    check(sys.argv[1])
