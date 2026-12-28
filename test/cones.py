#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Radial shadings of all kinds against the equation of their circles, and thousands of shadings without a clip."""

import math
import random
import sys
import tempfile
from pdfwriter import document, render

CELLS, SIZE = 6, 24
COLORS = (1.0, 0.9, 0.1), (0.1, 0.2, 0.8)


def circles(r):
    """Two circles in a cell, some with a common centre, some one in the other, some apart, some that touch."""
    kind = r.randrange(5)
    a = [r.uniform(4, 20), r.uniform(4, 20), r.choice([0, 0, r.uniform(0, 8)])]
    b = [r.uniform(4, 20), r.uniform(4, 20), r.choice([0, a[2], r.uniform(1, 9), r.uniform(1, 9)])]
    if kind < 3:
        turn, far = r.uniform(0, 6.3), (0, 0.7, 1)[kind] * abs(a[2] - b[2])
        b[:2] = a[0] + far * math.cos(turn), a[1] + far * math.sin(turn)
    return [round(v, 3) for v in a + b], (r.random() < 0.5, r.random() < 0.5)


def parameter(coords, extend, x, y):
    """The last circle through a point (ISO 32000-1, 8.7.4.5.4), or None"""
    x0, y0, r0, x1, y1, r1 = coords
    dx, dy, dr, x, y = x1 - x0, y1 - y0, r1 - r0, x - x0, y - y0
    a, b, c = dx * dx + dy * dy - dr * dr, x * dx + y * dy + r0 * dr, x * x + y * y - r0 * r0
    if abs(a) < 1e-9:
        roots = [c / (2 * b)] if b else []
    else:
        root = b * b - a * c
        roots = [(b + side * math.sqrt(root)) / a for side in (1, -1)] if root >= 0 else []
    for s in sorted(roots, reverse=True):
        if r0 + s * dr >= 0 and (s >= 0 or extend[0]) and (s <= 1 or extend[1]):
            return min(max(s, 0), 1)
    return None


def difference(found, coords, extend, column, row, n):
    """How far a pixel is from the mean colour of n by n points in it"""
    mean = [0, 0, 0]
    for i in range(n * n):
        s = parameter(coords, extend, column + (i % n + 0.5) / n, SIZE - row - (i // n + 0.5) / n)
        for j in range(3):
            mean[j] += 255 if s is None else 255 * (COLORS[0][j] + s * (COLORS[1][j] - COLORS[0][j]))
    return max(abs(a - b / n**2) for a, b in zip(found, mean))


def shading(coords, extend):
    ends = " ".join("true" if v else "false" for v in extend)
    color = [" ".join(map(str, c)) for c in COLORS]
    return (
        f"<< /ShadingType 3 /ColorSpace /DeviceRGB /Coords [{' '.join(map(str, coords))}] /Extend [{ends}] "
        f"/Function << /FunctionType 2 /Domain [0 1] /N 1 /C0 [{color[0]}] /C1 [{color[1]}] >> >>"
    )


def cells(folder, binary, seed):
    r = random.Random(seed)
    kinds = [circles(r) for _ in range(CELLS * CELLS)]
    code = "".join(
        f"q 1 0 0 1 {i % CELLS * SIZE} {i // CELLS * SIZE} cm 0 0 {SIZE} {SIZE} re W n /S{i} sh Q\n"
        for i in range(len(kinds))
    )
    names = " ".join(f"/S{i} {shading(*k)}" for i, k in enumerate(kinds))
    side = CELLS * SIZE
    out = render(folder, binary, document(code, [], f"/Shading << {names} >>", size=(side, side)), side)
    assert out and out[:2] == (side, side)
    total = 0
    for i, kind in enumerate(kinds):
        for row in range(SIZE):
            for column in range(SIZE):
                at = 3 * ((side - (i // CELLS + 1) * SIZE + row) * side + i % CELLS * SIZE + column)
                found = out[2][at : at + 3]
                error = difference(found, *kind, column, row, 2)
                if error > 3:
                    error = difference(found, *kind, column, row, 12)
                assert error <= 30, (seed, i, kind, row, column, list(found), error)
                total += error
    assert total < 0.3 * side * side, (seed, total)


def balls(folder, binary):
    """Balls without a clip leave the rest of the page alone, and cost no more than their own pixels."""
    r = random.Random(7)
    sphere = shading((-0.35, 0.35, 0, 0, 0, 1), (True, False))
    places = [(r.randrange(10, 990), r.randrange(10, 990), r.randrange(3, 9)) for _ in range(3000)]
    code = "".join(f"q {s} 0 0 {s} {x} {y} cm /S sh Q\n" for x, y, s in places)
    out = render(folder, binary, document(code, [], f"/Shading << /S {sphere} >>", size=(1000, 1000)), 1000)
    assert out and out[:2] == (1000, 1000)
    near = bytearray(1000 * 1000)
    for x, y, s in places:
        for row in range(1000 - y - s - 1, 1000 - y + s + 1):
            near[1000 * row + x - s - 1 : 1000 * row + x + s + 1] = b"\1" * (2 * s + 2)
    assert all(near[i] or out[2][3 * i : 3 * i + 3] == b"\xff\xff\xff" for i in range(1000 * 1000))
    x, y, s = places[-1]
    assert out[2][3 * (1000 * (999 - y) + x)] < 200


def bands(folder, binary):
    """An axial shading that does not extend is a band across the page. The last one through a point is seen."""
    r = random.Random(8)
    places = [(r.randrange(-300, 1000), r.randrange(1000)) for _ in range(1000)]
    code = "".join(f"q 1 0 0 1 {x} {y} cm /S sh Q\n" for x, y in places)
    band = shading((0, 0, 3, 1), (False, False)).replace("/ShadingType 3", "/ShadingType 2")
    out = render(folder, binary, document(code, [], f"/Shading << /S {band} >>", size=(1000, 1000)), 1000)
    assert out and out[:2] == (1000, 1000)
    seen = 0
    for _ in range(2000):
        column, row = r.randrange(1000), r.randrange(1000)
        for x, y in reversed(places):
            s = (3 * (column + 0.5 - x) + 999.5 - row - y) / 10
            if -0.25 < s < 1.25:
                break
        if 0.25 < s < 0.75:
            color = [255 * (a + s * (b - a)) for a, b in zip(*COLORS)]
            found = out[2][3 * (1000 * row + column) :][:3]
            assert max(abs(a - b) for a, b in zip(found, color)) < 2, (column, row, list(found), color)
            seen += 1
    assert seen > 500


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        for seed in range(4):
            cells(work, sys.argv[1], seed)
        balls(work, sys.argv[1])
        bands(work, sys.argv[1])
    print(f"{4 * CELLS * CELLS} radial shadings, 3000 balls and 1000 bands passed")
