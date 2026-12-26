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


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        for i, split, pdf, expected in cases():
            output = render(Path(work), sys.argv[1], pdf, 8)
            assert output and output[:2] == (8, 8), (i, split)
            errors = [abs(a - b) for a, b in zip(output[2], expected)]
            assert max(errors) <= 1, (i, split, max(errors))
    print("All 12 shading representations agree with analytic pixels")
