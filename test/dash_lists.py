#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Long lists of dashes: a line with one looks like its dashes drawn one by one, and like an even
share of ink where they are far finer than a pixel."""

from pathlib import Path
import random
import sys
import tempfile
from pdfwriter import document, render

SIDE = 300
ROWS = [(10, 12 + 9 * k, 290, 16 + 8.7 * k) for k in range(30)]


def page(work, binary, code, lengths, phases=(0,), direct=False):
    numbers = "[" + " ".join(f"{v:.9f}" for v in lengths) + "]"
    states = " ".join(f"/D{i} << /D [{numbers if direct else '4 0 R'} {phase}] >>" for i, phase in enumerate(phases))
    out = render(work, binary, document(code, size=(SIDE, SIDE), resources=f"/ExtGState << {states} /half << /CA .5 >> >>",
                                        extra=[numbers]), SIDE)
    assert out, code[:80]
    return out[2]


def lines(rows=ROWS):
    return " ".join(f"{x} {y} m {z} {t} l S" for x, y, z, t in rows)


def one_by_one(lengths, phase, rows=ROWS):
    """A list with an odd number of lengths goes on with gaps for dashes."""
    lengths = lengths * (1 + len(lengths) % 2)
    code = []
    for x, y, z, t in rows:
        size = ((z - x) ** 2 + (t - y) ** 2) ** 0.5
        u, v, at, i = (z - x) / size, (t - y) / size, -(phase % sum(lengths)), 0
        while at < size:
            a, b = max(at, 0), min(at + lengths[i % len(lengths)], size)
            if i % 2 == 0 and b > a:
                code.append(f"{x + a * u:.7f} {y + a * v:.7f} m {x + b * u:.7f} {y + b * v:.7f} l S")
            at += lengths[i % len(lengths)]
            i += 1
    return " ".join(code)


def check(binary):
    r = random.Random(1)
    with tempfile.TemporaryDirectory() as name:
        work = Path(name)
        for count, phase, cap in [(256, 0, 0), (257, 700.5, 0), (3000, 5000, 1), (3001, 12000, 2)]:
            lengths = [round(r.uniform(3, 9), 3) for _ in range(count)]
            pen = f"2 w {cap} J "
            got = page(work, binary, pen + "/D0 gs " + lines(), lengths, [phase])
            want = page(work, binary, pen + one_by_one(lengths, phase), [1])
            assert max(abs(a - b) for a, b in zip(got, want)) <= 24, (count, phase)
            assert sum(abs(a - b) for a, b in zip(got, want)) <= 0.02 * len(got), (count, phase)
        even = page(work, binary, "2 w /half gs " + lines(), [1])
        for count, size, scale in [(1000, 3e-3, 1), (1000, 1e-3, 1), (1000, 1e-4, 1), (1000, 1e-6, 1),
                                   (100, 6e-3, 1), (20, 1e-2, 1), (1000, 1, 1e-4), (100000, 1, 1e-6)]:
            # The scale at which the lines are drawn is not that at which the dashes were chosen.
            drawn = lines([tuple(v / scale for v in row) for row in ROWS])
            fine = page(work, binary, f"/D0 gs {scale:.9f} 0 0 {scale:.9f} 0 0 cm {2 / scale} w {drawn}",
                        [v for _ in range(count // 2) for v in [size * r.uniform(0.5, 1.5)] * 2])
            assert max(abs(a - b) for a, b in zip(fine, even)) <= 6, (count, size, scale)
        # The list is read once for all lines, whatever the phase of each.
        phases = [7 * k for k in range(2000)]
        many = " ".join(f"/D{k % 2000} gs {k % 280 + 5} {k // 280 * 2 + 5} m 9 0 l S" for k in range(40000))
        page(work, binary, many, [3, 2] * 50000, phases)
        page(work, binary, "\n".join(f"/D0 gs {k % 280 + 5} {k // 280 * 2 + 5} m 9 0 l S" for k in range(40000)),
             [3, 2] * 50000, direct=True)
    print("14 long lists of dashes passed")


if __name__ == "__main__":
    check(sys.argv[1])
