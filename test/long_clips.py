#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Long compound clips. Exact per-pixel areas and equivalent short drawings.

Run long_clips.py build/native and add --large to include half a million sides.
"""

import sys
import tempfile
from pdfwriter import document, render

W, H = 160, 112
SHADE = """/Shading << /S << /ShadingType 2 /ColorSpace /DeviceRGB
/Coords [0 0 160 0] /Extend [true true]
/Function << /FunctionType 2 /Domain [0 1] /N 1 /C0 [0 0 0] /C1 [1 0 0] >> >> >>"""


def hatch(pairs, turn=False, shaded=False, shared=False):
    """One column contains a whole number of triangular teeth.
    The covered fraction falls linearly from one to zero up the page."""
    units = 2 * pairs
    code = bytearray(b"0 1 1 0 0 0 cm " if turn else b"")
    code.extend(f"{1 / units:.14f} 0 0 1 0 0 cm {8 * units} 8 m\n".encode())
    for x in range(8 * units, (W - 8) * units, 2):
        code.extend(f"{x + 1} {H - 8} l {x + 2} 8 l\n".encode())
    rule = "W*" if turn else "W"
    code.extend(f"{rule} n {units} 0 0 1 0 0 cm ".encode())
    code.extend(b"/S sh" if shaded else f"0 0 {W} {H} re f".encode())
    if shared:
        code.extend(f" 0 0 1 rg 0 0 {W // 2} {H} re f".encode())
    return document(bytes(code), resources=SHADE, size=(H, W) if turn else (W, H))


def check_hatch(work, binary, pairs, turn=False, shaded=False, shared=False):
    result = render(work, binary, hatch(pairs, turn, shaded, shared), W)
    assert result and result[:2] == ((H, W) if turn else (W, H))
    w, h, pixels = result
    if shaded:
        shade = render(work, binary, document("/S sh", resources=SHADE, size=(W, H)), W)[2]
    for y in range(H):
        for x in range(W):
            a, b = (y, x) if turn else (x, y)
            i = 3 * ((h - 1 - b) * w + a)
            expected = 255
            if 8 <= x < W - 8 and 8 <= y < H - 8:
                expected = round(255 * (y + .5 - 8) / (H - 16))
            # The green channel sees black through either ink or the gradient.
            assert abs(pixels[i + 1] - expected) <= 1, (pairs, x, y, pixels[i + 1], expected)
            red = round(expected + (255 - expected) * shade[i] / 255) if shaded else expected
            blue = 255 if shared and x < W // 2 else expected
            assert abs(pixels[i] - red) <= 1 and abs(pixels[i + 2] - blue) <= 1


def check_profile(work, binary, large):
    # Asymmetric teeth of varying height in a small chart on a larger sheet.
    # Integrate each one separately. The horizontal offset of its tip
    # doesn't affect its area in any of the rows of its own column.
    w, h, left, bottom = (2304, 2048, 1013, 491) if large else (W, H, 8, 8)
    pairs, columns = 32, W - 16
    units = 4 * pairs
    commands = [f"{1 / units} 0 0 1 {left} {bottom} cm 0 0 m"]
    expected = bytearray(b"\xff") * (w * h)
    for x in range(columns):
        heights = []
        for k in range(x * pairs, (x + 1) * pairs):
            height = 8 * (1 + (k * 13 + k // 7) % 12)
            heights.append(height)
            commands.append(f"{4 * k + 1} {height} l {4 * k + 4} 0 l")
        for y in range(max(heights)):
            area = sum(1 - (y + .5) / height for height in heights if y < height) / pairs
            expected[(h - 1 - bottom - y) * w + left + x] = round(255 * (1 - area))
    commands.append(f"W* n {units} 0 0 1 {-left} {-bottom} cm 0 0 {w} {h} re f")
    result = render(work, binary, document(" ".join(commands), size=(w, h)), w)
    assert result and result[:2] == (w, h)
    green = result[2][1::3]
    assert max(abs(a - b) for a, b in zip(green, expected)) <= 1


def split(points, n):
    """Use exact dyadic subdivisions of the same straight polygon."""
    x, y = points[0]
    result = [f"{x} {y} m"]
    for u, v in points[1:] + points[:1]:
        for i in range(1, n + 1):
            result.append(f"{x + (u - x) * i / n} {y + (v - y) * i / n} l")
        x, y = u, v
    return " ".join(result) + " h "


def check_equivalent(work, binary, large):
    # A reversed inner contour and an intersecting one inside a slanted
    # window, including self-crossings, transparency and two different CTMs.
    outer = [(3, 18), (135, 2), (120, 101), (32, 84), (151, 68), (6, 72)]
    hole = [(25, 24), (45, 65), (85, 52), (92, 28)]
    mark = "1 0 0 1 3 -4 cm /A gs .1 .8 .3 rg 15 5 m 140 100 l 148 7 l 11 94 l f*"
    background = ".7 .3 .5 rg 0 0 160 112 re f "
    opening = "6.9 7.6 146.2 96.2 re W n 1 11 m 143 0 l 158 105 l 15 111 l h W n "
    resources = "/ExtGState << /A << /ca .63 >> >>"

    def pixels(path, rule, paint=mark):
        pdf = document(background + opening + path + rule + " n " + paint, resources=resources, size=(W, H))
        return render(work, binary, pdf, W)[2]

    for rule in "W", "W*":
        for paint in mark, "1 0 0 RG 4 w 12 10 m 127 86 l 68 83 l S":
            short, long = (pixels(split(outer, n) + split(hole, n), rule, paint) for n in (1, 1024))
            assert max(abs(x - y) for x, y in zip(short, long)) <= 1, (rule, paint)
        curve = "26 22 m 78 113 112 97 94 9 c h "
        short, long = (pixels(split(outer, n) + curve, rule) for n in (1, 2048))
        assert max(abs(x - y) for x, y in zip(short, long)) <= 1, rule
    # Opposite walks cancel in pairs even when other copies remain.
    a, b, c = split(outer, 1), split(outer[::-1], 1), split(hole, 1)
    many = 65536 if large else 1024
    for rule in "W", "W*":
        for extra in 1, 2:
            dense = pixels(a * (many + extra) + b * many + c, rule)
            simple = pixels(a * extra + c, rule)
            assert max(abs(x - y) for x, y in zip(dense, simple)) <= 1, (rule, extra)


def check_tiles(work, binary):
    def pixels(rects, rule):
        code = f"{rects} {rule} n 0 g 0 0 32 32 re f"
        return render(work, binary, document(code, size=(32, 32)), 32)[2]

    for rule in ("W", "W*"):
        black = bytes(3 * 32 * 32)
        for parts in ("0 0 16 32 re 32 0 -16 32 re", "0 0 32 9 re 0 9 32 23 re",
                      "0 0 16 16 re 16 0 16 16 re 0 16 32 16 re"):
            assert pixels(parts, rule) == black
        # Stripes with a gap, a short side or an overlap leave some paper.
        gap = pixels("0 0 15 32 re 16 0 16 32 re", rule)
        assert sum(gap) == 255 * 3 * 32
        short = pixels("0 0 16 32 re 16 0 16 31 re", rule)
        assert sum(short) == 255 * 3 * 16
        overlap = pixels("0 0 17 32 re 16 0 16 32 re", rule)
        assert sum(overlap) == (255 * 3 * 32 if rule == "W*" else 0)



if __name__ == "__main__":
    large = "--large" in sys.argv
    with tempfile.TemporaryDirectory() as work:
        for pairs in (2, 64, 2048) if large else (2, 64):
            check_hatch(work, sys.argv[1], pairs)
            check_hatch(work, sys.argv[1], pairs, turn=True)
            check_hatch(work, sys.argv[1], pairs, shaded=True)
            check_hatch(work, sys.argv[1], pairs, shared=True)
        check_tiles(work, binary=sys.argv[1])
        check_profile(work, sys.argv[1], large)
        check_equivalent(work, sys.argv[1], large)
        print("Long clip areas, crossings, reversals, repeats, strokes and layer masks passed")
