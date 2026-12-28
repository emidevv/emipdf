#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Independent expected pixels for direct and pattern calculator shadings."""

from pathlib import Path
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


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        page_grid(Path(work), sys.argv[1])
        for i, split, pdf, expected in cases():
            output = render(Path(work), sys.argv[1], pdf, 8)
            assert output and output[:2] == (8, 8), (i, split)
            errors = [abs(a - b) for a, b in zip(output[2], expected)]
            assert max(errors) <= 1, (i, split, max(errors))
    print("All 20 shading representations agree with analytic pixels")
