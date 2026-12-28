#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lines with dashes finer than a pixel: the mean grey of those that lie on each other, and modes and clips."""

from pathlib import Path
import sys
import tempfile
from pdfwriter import document, render

LINE = "0 50 m 100 50 l"


def dashed(on, off, phase, code):
    return f"[{on} {off}] {phase} d {code} "


# Contents, and how much of the page is black. Two pixels to a point: the
# finer dashes have 25 periods in a pixel, the others 2.
CASES = [
    (dashed(0.0625, 0.1875, 0, f"{LINE}\n" * 6600 + "S"), 0.25),
    (dashed(1, 1, 0, f"{LINE} 0 20 m 100 20 l\n" * 3300 + "S"), 0.5),
]
for k in (0.16, 1):
    apart = "".join(f"0 {i % 9 + 45} m 100 {i % 9 + 46} l S " for i in range(20000))
    CASES += [
        # Painted again a line gets darker, but not within one path.
        (dashed(k / 16, k / 16 * 3, 0, f"{LINE} " * 3 + "S"), 0.25),
        (dashed(k / 16, k / 16 * 3, 0, f"{LINE} S " * 3), 1 - 0.75**3),
        # The dashes of one line in the gaps of the other, twice.
        ((dashed(k / 16, k / 16, 0, f"{LINE} S") + dashed(k / 16, k / 16, k / 16, f"{LINE} S")) * 2, 1),
        # Heaps, where only the share of the ink counts.
        (dashed(k / 16, k / 16 * 3, 0, ".8 G " + f"{LINE} S " * 20000), 0.2),
        (dashed(k / 16, k / 16 * 3, 0, ".8 G " + apart), 0.2),
    ]


ROUND = "50 5 m 95 5 95 95 50 95 c 5 95 5 5 50 5 c W n "


def alike(work, binary, mode, clip):
    """Dashes that nobody can see are the same as their share of the ink as the opacity of a line."""
    pages = []
    for dash, alpha in ("[.00001 .00003] 0 d", 1), ("", 0.25):
        looks = f"/ExtGState << /D << /BM /{mode} /CA {alpha} >> >>"
        lines = "10 20 m 90 60 l 10 45 m 90 95 l S"
        code = f".9 .8 .4 rg 0 0 100 100 re f {clip} .2 .5 .9 RG 12 w /D gs {dash} {lines}"
        pages.append(render(work, binary, document(code, resources=looks, size=(100, 100)), 200))
        assert pages[-1], (mode, clip)
    far = max(abs(a - b) for a, b in zip(pages[0][2], pages[1][2]))
    assert far <= 4, (mode, clip, far)


def check(binary):
    with tempfile.TemporaryDirectory() as work:
        for code, want in CASES:
            out = render(Path(work), binary, document("130 w " + code, size=(100, 100)), 200)
            assert out, code[:80]
            inner = b"".join(out[2][3 * (y * 200 + 20) : 3 * (y * 200 + 180)] for y in range(20, 180))
            got = 1 - sum(inner) / (255 * len(inner))
            assert abs(got - want) < 0.012, (code[:80], got, want)
        for mode in "Normal", "Multiply", "Difference", "Luminosity":
            for clip in "", ROUND:
                alike(Path(work), binary, mode, clip)
    print(f"{len(CASES)} pages of fine dashes on each other passed, and with modes and clips")


if __name__ == "__main__":
    check(sys.argv[1])
