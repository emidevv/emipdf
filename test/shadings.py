#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Independent expected pixels for direct and pattern calculator shadings."""

from math import sqrt
from pathlib import Path
from resource import RUSAGE_CHILDREN, getrusage
import sys
import tempfile
from pdfwriter import document, render, stream


def cases():
    common = "/FunctionType 4 /Domain [0 8 0 8] /Range "
    rgb = stream("{8 div exch 8 div exch .25}", common + "[0 1 0 1 0 1]")
    trio = [stream("{" + s + "}", common + "[0 1]") for s in ("pop 8 div", "exch pop 8 div", "pop pop .25")]
    for split in (False, True):
        for i in range(6):
            fn = "[4 0 R 5 0 R 6 0 R]" if split else "4 0 R"
            box = " /BBox [2 0 6 8]" if i == 2 else ""
            sh = f"<< /ShadingType 1 /ColorSpace /DeviceRGB /Domain [0 8 0 8] /Function {fn}{box} >>"
            res = "/Shading << /H " + sh + " >> /ExtGState << /G << /ca .5 >> >>"
            code = "/H sh"
            if i == 1:
                res = "/Pattern << /P << /PatternType 2 /Type /Pattern /Shading " + sh + " >> >>"
                code = "/Pattern cs /P scn 0 0 8 8 re f"
            if i == 3:
                code = "/G gs " + code
            if i == 4:
                code = "0 0 m 8 0 l 0 8 l h W n " + code
            if i == 5:
                code = "1.25 1 5.5 6 re W n " + code
            pixels = bytearray()
            for row in range(8):
                y = 7 - row
                for x in range(8):
                    opacity = 1
                    if i == 2:
                        opacity = 2 <= x < 6
                    if i == 3:
                        opacity = 0.5
                    if i == 4:
                        opacity = 0.5 if x + y == 7 else (x + y < 7)
                    if i == 5:
                        # A rectangular clip takes whole pixels.
                        opacity = 1 <= x < 7 and 1 <= y < 7
                    for c in ((x + 0.5) / 8, (y + 0.5) / 8, 0.25):
                        pixels.append(int(255 * (opacity * c + 1 - opacity) + 0.5))
            yield i, split, document(code, trio if split else [rgb], res, size=(8, 8)), pixels


def page_grid(folder, binary):
    # The six-unit pitch cannot be stored exactly as pixels per point.
    # Every center maps to an integer, even after shifting the crop box.
    opts = "/CropBox [5 7 155 97] /UserUnit 1.25"
    dom = "[-2 50 -2 50]"
    fn = stream(
        "{2 copy dup cvi eq exch dup cvi eq and {1} {0} ifelse 3 1 roll 48 div exch 48 div exch}",
        f"/FunctionType 4 /Domain {dom} /Range [0 1 0 1 0 1]",
    )
    for rotate in range(0, 360, 90):
        for swap in (False, True):
            mat = "0 3 -3 0 152 10" if swap else "3 0 0 3 8 10"
            sh = f"<< /ShadingType 1 /ColorSpace /DeviceRGB /Domain {dom} /Matrix [{mat}] /Function 4 0 R >>"
            pdf = document("/H sh", [fn], f"/Shading << /H {sh} >>", size=(190, 130), rotate=rotate, options=opts)
            w, h, out = render(folder, binary, pdf, 25)
            assert (w, h) == ((15, 25) if rotate % 180 else (25, 15))
            for j in range(h):
                for i in range(w):
                    x, y = [(i, 14 - j), (j, i), (24 - i, j), (24 - j, 14 - i)][rotate // 90]
                    u, v = (y, 24 - x) if swap else (x, y)
                    start = 3 * (j * w + i)
                    r, g, b = out[start : start + 3]
                    assert r == 255 and abs(g - 255 * u / 24) <= 1 and abs(b - 255 * v / 24) <= 1, (rotate, swap, i, j, r, g, b)


def through_boxes(folder, binary):
    # Half a million outlines in one clip, on every other pixel like a chessboard
    side = 1040
    fn = "<< /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [0 .2 1] /N 1 >>"
    res = f"/Shading << /H << /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 {side} 0] /Function {fn} >> >>"
    clip = " ".join(f"{x} {y} 1 1 re" for y in range(side) for x in range(y & 1, side, 2)) + " W n "
    plain, seen = (render(folder, binary, document(c + "/H sh", (), res, (side, side)), side) for c in ("", clip))
    assert plain and seen, "many outlines refused"
    for row in range(0, side, 13):
        for x in range(side):
            at = 3 * (row * side + x)
            want = b"\xff\xff\xff" if (side - 1 - row + x) & 1 else plain[2][at : at + 3]
            assert max(abs(a - b) for a, b in zip(seen[2][at : at + 3], want)) <= 1, ("many outlines", row, x)


def shade_at(x, y, coords, extend, bend):
    """The grey of a radial shading in one point, or None (ISO 32000-1, 8.7.4.5.4)."""
    x0, y0, r0, x1, y1, r1 = coords
    dx, dy, dr, x, y = x1 - x0, y1 - y0, r1 - r0, x - x0, y - y0
    a, b, c = dx * dx + dy * dy - dr * dr, x * dx + y * dy + r0 * dr, x * x + y * y - r0 * r0
    if not a:
        roots = [c / (2 * b)] if b else []
    else:
        w = b * b - a * c
        roots = sorted(((b + sqrt(w)) / a, (b - sqrt(w)) / a), reverse=True) if w >= 0 else []
    for s in roots:
        if r0 + s * dr >= 0 and (s >= 0 or extend[0]) and (s <= 1 or extend[1]):
            s = min(1, max(0, s))
            return 0.1 + 0.8 * (s if s < bend else s * s)
    return None


def circles(folder, binary):
    """Plain, at half strength, and as a soft mask, which other code paints in strips."""
    side = 90
    group = f"/Type /XObject /Subtype /Form /BBox [0 0 {side} {side}] /Group << /S /Transparency /CS /DeviceGray >> "
    cases = (
        ((45, 45, 0, 45, 45, 40), (False, False)),  # around one centre
        ((45, 45, 38, 45, 45, 9), (True, True)),
        ((30, 40, 5, 50, 45, 45), (False, True)),  # one inside the other
        ((60, 40, 44, 50, 45, 0), (False, False)),
        ((60, 40, 30, 50, 45, 10), (True, True)),
        ((20, 30, 8, 60, 60, 20), (True, False)),  # side by side
    )
    for coords, extend in cases:
        for bend in 1.0, 0.4:
            steep = "<< /FunctionType 2 /Domain [0 1] /C0 [.1] /C1 [.9] /N %d >>"
            joined = f"/Bounds [{bend}] /Encode [0 {bend} {bend} 1] /Functions [{steep % 1} {steep % 2}]"
            fn = steep % 1 if bend == 1 else f"<< /FunctionType 3 /Domain [0 1] {joined} >>"
            ends = " ".join("true" if e else "false" for e in extend)
            shade = f"/ShadingType 3 /ColorSpace /DeviceGray /Coords [{' '.join(map(str, coords))}] /Extend [{ends}]"
            res = f"/Shading << /H << {shade} /Function {fn} >> >>"
            states = "/ExtGState << /A << /ca .5 >> /M << /SMask << /S /Luminosity /G 4 0 R >> >> >>"
            forms = [stream("/H sh", group + f"/Resources << {res} >>")]
            seen = []
            for code in "/H sh", "/A gs /H sh", f"/M gs 0 0 {side} {side} re f":
                out = render(folder, binary, document(code, forms, res + states, (side, side)), side)
                assert out, (coords, code)
                seen.append(out[2][::3])
            for row in range(side):
                for x in range(side):
                    near = [
                        shade_at(x + u / 4, side - row - v / 4, coords, extend, bend)
                        for u in range(5)
                        for v in range(5)
                    ]
                    if None in near and any(g is not None for g in near):
                        continue
                    at, none = row * side + x, near[0] is None
                    if not none and max(near) - min(near) > 0.1:
                        continue
                    g = 0 if none else 255 * sum(near) / 25
                    want = (255, 255, 255) if none else (g, (g + 255) / 2, 255 - g)
                    for k in range(3):
                        assert abs(seen[k][at] - want[k]) <= 2, (coords, bend, k, x, row, seen[k][at], want[k])


def most_memory():
    """Megabytes, of all pages so far"""
    return getrusage(RUSAGE_CHILDREN).ru_maxrss >> (20 if sys.platform == "darwin" else 10)


def crowd(folder, binary):
    """Thousands of small groups filled with one shading, which moves along with them"""
    cells, side = 70, 280
    shade = "<< /ShadingType 1 /ColorSpace /DeviceRGB /Domain [0 4 0 4] /Function 4 0 R >>"
    fn = stream("{4 div exch 4 div exch .25}", "/FunctionType 4 /Domain [0 4 0 4] /Range [0 1 0 1 0 1]")
    group = "/Type /XObject /Subtype /Form /BBox [0 0 4 4] /Group << /S /Transparency >> /Resources << /Pattern "
    form = stream("/Pattern cs /P scn 0 0 4 4 re f", group + f"<< /P << /PatternType 2 /Shading {shade} >> >> >>")
    code = "/M gs " + " ".join(f"q 1 0 0 1 {4 * (i % cells)} {4 * (i // cells)} cm /X Do Q" for i in range(cells**2))
    res = "/XObject << /X 5 0 R >> /ExtGState << /M << /BM /Multiply >> >>"
    out = render(folder, binary, document(code, [fn, form], res, (side, side)), side)
    assert out and most_memory() < 100, ("many groups", most_memory())
    for row in range(side):
        for x in range(side):
            want = (x % 4 + 0.5) / 4, ((side - 1 - row) % 4 + 0.5) / 4, 0.25
            at = 3 * (row * side + x)
            seen = out[2][at : at + 3]
            assert all(abs(a - 255 * b) <= 1 for a, b in zip(seen, want)), ("many groups", row, x)


def behind_mesh(folder, binary):
    """Small marks with a rim, each through a soft mask as large as the page that shows a mesh"""
    corners = (0, 0), (255, 0), (255, 255), (0, 0), (255, 255), (0, 255)
    bits = "/BitsPerCoordinate 8 /BitsPerComponent 8 /BitsPerFlag 8 /Decode [0 1000 0 1000 0 1]"
    mesh = stream(bytes(b for x, y in corners for b in (0, x, y, 102)), "/ShadingType 4 /ColorSpace /DeviceGray " + bits)
    group = "/Type /XObject /Subtype /Form /BBox [0 0 1000 1000] /Group << /S /Transparency /CS /DeviceGray >> "
    veil = stream("/S sh", group + "/Resources << /Shading << /S 4 0 R >> >>")
    marks = [(20 + 48 * (i % 20), 20 + 48 * (i // 20)) for i in range(400)]
    code = " ".join(f"q /M gs 0 0 1 rg 1 0 0 RG 4 w {x} {y} 12 12 re B Q" for x, y in marks)
    res = "/ExtGState << /M << /SMask << /S /Luminosity /G 5 0 R >> >> >>"
    out = render(folder, binary, document(code, [mesh, veil], res, (1000, 1000)), 1000)
    assert out and most_memory() < 100, ("behind a mesh", most_memory())
    for x, y in marks:
        for shift, want in (6, (153, 153, 255)), (0, (255, 153, 153)), (-6, (255, 255, 255)):
            at = 3 * ((999 - y - 6) * 1000 + x + shift)
            assert all(abs(a - b) <= 1 for a, b in zip(out[2][at : at + 3], want)), ("behind a mesh", x, y, shift)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        crowd(Path(work), sys.argv[1])
        behind_mesh(Path(work), sys.argv[1])
        page_grid(Path(work), sys.argv[1])
        through_boxes(Path(work), sys.argv[1])
        circles(Path(work), sys.argv[1])
        for i, split, pdf, expected in cases():
            output = render(Path(work), sys.argv[1], pdf, 8)
            assert output and output[:2] == (8, 8), (i, split)
            errors = [abs(a - b) for a, b in zip(output[2], expected)]
            assert max(errors) <= 1, (i, split, max(errors))
    print("All 20 shading representations agree with analytic pixels")
