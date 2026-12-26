#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Random marks, each drawn small and again some times as large. What a mark covers
is exact at both sizes, so that a fault of either of them shows in the averages."""

from concurrent.futures import ThreadPoolExecutor
from math import cos, pi, sin
from random import Random
import os
import sys
import tempfile

from pdfwriter import document, render
import numpy as np

UNITS = 240


def lines(r, x, y, step):
    """Steps in eight directions, often there and back again."""
    out = [f"{x:g} {y:g} m"]
    for _ in range(r.choice([4, 20, 60, 150])):
        a, b = r.choice([(1, 0), (0, 1), (1, 1), (1, -1)])
        way = step * r.choice([-3, -2, -1, 1, 2, 3])
        x, y = x + way * a, y + way * b
        out.append(f"{x:g} {y:g} l")
    return " ".join(out)


def curves(r, x, y, step):
    def near():
        return f"{x + step * r.randrange(-6, 7):g} {y + step * r.randrange(-6, 7):g}"

    return " ".join(
        [near() + " m"] + [" ".join(near() for _ in range(3)) + " c" for _ in range(r.choice([2, 9, 30, 90]))]
    )


def page(r, side):
    """Turned about the middle of the page and cut at whole pixels."""
    unit, turn = UNITS / side, r.choice([0, 0, 45, 90, r.uniform(0, 360)]) * pi / 180
    (a, b), (c, d) = (sorted(r.randrange(-20, side + 20) for _ in range(2)) for _ in range(2))
    cut = (
        f"{a * unit + 0.001:.4f} {c * unit + 0.001:.4f} {(b - a + 1) * unit - 0.002:.4f} {(d - c + 1) * unit - 0.002:.4f} re W n "
        if r.random() < 0.5
        else ""
    )
    c, s = cos(turn), sin(turn)
    turned = f"{c:.6f} {s:.6f} {-s:.6f} {c:.6f} {120 * (1 - c + s):.4f} {120 * (1 - c - s):.4f} cm "
    kind = r.choice([lines, curves])
    # A bend too small to be seen becomes a corner, which has to look the same.
    pen = f"{r.choice([3, 8, 15, 30, 60])} w {1 if kind is curves else r.choice([0, 1, 2])} j {1 if kind is curves else r.choice([0, 1, 2])} J "
    path = kind(r, r.uniform(0, UNITS), r.uniform(0, UNITS), r.choice([0.6, 1, 2.5, 5, 7, 20]))
    return cut + turned + pen + path + r.choice([" ", " h "]) + r.choice(["f", "f*", "S", "S", "S", "B", "B*"])


def check(binary, seed):
    r = Random(seed)
    side, k = r.choice([(120, 4), (200, 3), (333, 2)])
    code = page(r, side)
    with tempfile.TemporaryDirectory() as work:
        small, large = (render(work, binary, document(code, size=(UNITS, UNITS)), n) for n in (side, side * k))
    assert small and large, (seed, code)
    a = np.frombuffer(small[2], np.uint8).reshape(side, side, 3)
    b = np.frombuffer(large[2], np.uint8).reshape(side, k, side, k, 3).mean((1, 3))
    off = np.sort(abs(a - b).max(2), axis=None)
    assert off[-1] < 60 and off[-10] < 25, (seed, off[-1], off[-10], code)


if __name__ == "__main__":
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        for _ in pool.map(lambda seed: check(sys.argv[1], seed), range(count)):
            pass
    print(count, "marks look the same at two sizes")
