# SPDX-License-Identifier: AGPL-3.0-or-later
"""Marks under chains of clips that cross themselves and each other, many of them
each under a clip of its own, and some of these too intricate to cut the mark by
them exactly. What a pixel shows follows from the windings around its middle,
wherever no side passes near it. The library may not be asked.
"""

from math import cos, hypot, pi, sin
import random
from resource import RUSAGE_CHILDREN, getrusage
import sys
import tempfile
from pdfwriter import document, render

SIDE = 240


def outline(r, x, y, size):
    n = r.choice((3, 4, 5, 9, 25))
    kind = r.choice(("wild", "star", "ring", "box"))
    if kind == "wild":
        return [(x + r.uniform(-size, size), y + r.uniform(-size, size)) for _ in range(n)]
    if kind == "box":
        w, h = r.uniform(0.3, 1) * size, r.uniform(0.3, 1) * size
        return [(x - w, y - h), (x + w, y - h), (x + w, y + h), (x - w, y + h)]
    turns = 4 * pi if kind == "star" else 2 * pi
    return [
        (x + size * r.uniform(0.5, 1) * cos(turns * i / n), y + size * r.uniform(0.5, 1) * sin(turns * i / n))
        for i in range(n)
    ]


def tangle(r, x, y, size):
    return [[(round(x + r.gauss(0, size), 2), round(y + r.gauss(0, size), 2)) for _ in range(500)]], False


def shape(r, x, y, size):
    parts = [
        outline(r, x + r.uniform(-0.3, 0.3) * size, y + r.uniform(-0.3, 0.3) * size, size)
        for _ in range(r.choice((1, 1, 1, 3)))
    ]
    return [[(round(a, 2), round(b, 2)) for a, b in p] for p in parts], r.random() < 0.3


def code(parts):
    return " ".join(
        " ".join(f"{x:.2f} {y:.2f} {'l' if i else 'm'}" for i, (x, y) in enumerate(p)) + " h" for p in parts
    )


def inside(shape, x, y):
    """Whether it covers this point, None if a side passes near."""
    parts, even = shape
    winding = 0
    for p in parts:
        for (ax, ay), (bx, by) in zip(p, p[1:] + p[:1]):
            dx, dy = bx - ax, by - ay
            t = max(0, min(1, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy or 1)))
            if hypot(ax + t * dx - x, ay + t * dy - y) < 1.6:
                return None
            if (ay <= y) != (by <= y) and ax + (y - ay) * dx / dy < x:
                winding += 1 if dy > 0 else -1
    return bool(winding & 1 if even else winding)


def shown(marks, x, y):
    for clips, mark, color in reversed(marks):
        seen = [inside(s, x, y) for s in (*clips, mark)]
        if False in seen:
            continue
        if None in seen:
            return None
        return color
    return 255, 255, 255


def check(work, binary, seed):
    r = random.Random(seed)
    marks, text = [], []
    for _ in range(r.choice((1, 4, 25))):
        x, y, size = r.uniform(40, 200), r.uniform(40, 200), r.uniform(30, 150)
        clips = [shape(r, x, y, size) for _ in range(r.choice((1, 2, 3, 6)))]
        if r.random() < 0.2:
            clips[-1] = tangle(r, x, y, size)
        text.append("q " + " ".join(f"{code(p)} {'W*' if even else 'W'} n" for p, even in clips))
        for _ in range(r.choice((1, 1, 2, 12))):
            mark = shape(r, x + r.uniform(-1, 1) * size, y + r.uniform(-1, 1) * size, r.choice((6, 30, 100)))
            color = tuple(r.choice((0, 51, 102, 204)) for _ in range(3))
            text.append(" ".join(f"{c / 255:.1f}" for c in color) + f" rg {code(mark[0])} {'f*' if mark[1] else 'f'}")
            marks.append((clips, mark, color))
        text.append("Q")
    picture = render(work, binary, document("\n".join(text), size=(SIDE, SIDE)), SIDE)
    assert picture, f"page {seed} was refused"
    clear = 0
    for _ in range(100):
        i, j = r.randrange(SIDE), r.randrange(SIDE)
        color = shown(marks, i + 0.5, SIDE - j - 0.5)
        if color is None:
            continue
        clear += 1
        at = 3 * (j * SIDE + i)
        found = tuple(picture[2][at : at + 3])
        assert max(abs(a - b) for a, b in zip(found, color)) <= 1, f"page {seed}, pixel {i} {j}: {found}, not {color}"
    return clear


def words(work, binary, count):
    """So many words within two letters: the picture, and what it costs."""
    r = random.Random(count)
    text = ["BT 7 Tr /F 200 Tf 20 60 Td (AB) Tj ET 0 0 240 240 re f 0 .5 1 rg"]
    text += [f"BT 0 Tr /F 9 Tf {r.randint(0, 220)} {r.randint(40, 220)} Td (abcdef) Tj ET" for _ in range(count)]
    font = "/Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> >>"
    before = getrusage(RUSAGE_CHILDREN).ru_utime
    picture = render(work, binary, document("\n".join(text), (), font, (SIDE, SIDE)), SIDE)
    assert picture, f"{count} words were refused"
    return picture[2], getrusage(RUSAGE_CHILDREN).ru_utime - before


with tempfile.TemporaryDirectory() as work:
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    clear = sum(check(work, sys.argv[1], seed) for seed in range(count))
    assert clear > 25 * count, clear
    (_, some), (picture, many) = (words(work, sys.argv[1], n) for n in (800, 7000))
    assert many < 20 * max(some, 0.04), f"7000 words in a clip take {many:.2f} s, 800 only {some:.2f}"
    assert picture[:3] == picture[-3:] == b"\xff" * 3 and bytes((0, 128, 255)) in picture
    print(f"{count} pages of marks under chains of clips, {clear} pixels passed")
