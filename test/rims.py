# SPDX-License-Identifier: AGPL-3.0-or-later
"""At the edge of a clip each pixel shows a share of what lies within it and the rest of the
backdrop, however many marks cover each other there and whoever paints them. White paper
under the last mark must not shine through. An upright box takes all pixels that it
touches instead, also if a point without a side follows it.
"""

from math import cos, sin
import sys
import tempfile
from pdfwriter import document, render, stream

W, H = 96, 80
BACK, TOP = (0, 0, 255), (204, 51, 0)
COLOR = "0.8 0.2 0"
PAGE = f"0 0 {W} {H} re"
# Upright on the left and on the right, each side in the middle of a pixel.
OUTLINE = "20.5 10 m 60.5 10 l 60.5 70 l 40 75 l 20.5 70 l h"
BOXES = ("20.5 10 40 60 re", "20.5 10 40 60 re 60.5 10 m h", "20.5 10 40 60 re 30 20 m 40 30 m h")
FORM = f"/Type /XObject /Subtype /Form /BBox [0 0 {W} {H}]"
CELL = "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 8 8] /XStep 8 /YStep 8"
EXTRA = (
    f"<< /ShadingType 1 /ColorSpace /DeviceRGB /Domain [0 {W} 0 {H}] /Function 5 0 R >>",
    stream(f"{{ pop pop {COLOR} }}", f"/FunctionType 4 /Domain [0 {W} 0 {H}] /Range [0 1 0 1 0 1]"),
    "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 96 0] /Extend [true true] /Function 7 0 R >>",
    f"<< /FunctionType 2 /Domain [0 1] /C0 [{COLOR}] /C1 [{COLOR}] /N 1 >>",
    stream(f"{COLOR} rg {PAGE} f", FORM),
    stream(f"{COLOR} rg {PAGE} f", FORM + " /Group << /S /Transparency /CS /DeviceRGB /I true >>"),
    stream(bytes(TOP), "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 /ColorSpace /DeviceRGB"),
    stream(f"{COLOR} rg 0 0 8 8 re f", CELL + " /Resources << >>"),
)
RESOURCES = "/Shading << /F 4 0 R /A 6 0 R >> /XObject << /X 8 0 R /G 9 0 R /I 10 0 R >> /Pattern << /P 11 0 R >>"
MARKS = {
    "fill": f"{COLOR} rg {PAGE} f",
    "stroke": f"{COLOR} RG 200 w 0 40 m 96 40 l S",
    "function": "/F sh",
    "axial": "/A sh",
    "form": "/X Do",
    "group": "/G Do",
    "picture": f"q {W} 0 0 {H} 0 0 cm /I Do Q",
    "pattern": f"/Pattern cs /P scn {PAGE} f",
}
WITHIN = {
    "alone": "{}",
    "in a box": "q 4 4 88 72 re W n {} Q",
    "in a form's box": "q 4.3 4.3 88 72 re W n q 2 2 90 76 re W n {} Q Q",
    "in a second outline": "q 10 5 m 90 5 l 90 60 l 50 78 l 10 78 l h W n {} Q",
}


def levels(count):
    """Paint in clips that lie one inside the other, and out of all of them again"""
    code = "q"
    for i in range(count):
        points = [(48 + (90 - 80 * i / count) * cos(k + i / 50), 40 + (90 - 80 * i / count) * sin(k + i / 50)) for k in range(6)]
        code += " " + " ".join(f"{x:.3f} {y:.3f} {'l' if k else 'm'}" for k, (x, y) in enumerate(points))
        code += f" h W n {i % 2} g {PAGE} f"
    return code + " Q"


def check(work, binary, name, code, clip=f"{OUTLINE} W n {PAGE} f", rim=0.5):
    text = f"0 0 1 rg {PAGE} f q 1 g {clip} {code} Q"
    picture = render(work, binary, document(text, EXTRA, RESOURCES, (W, H)), W)
    assert picture, f"{name} was refused"
    row = picture[2][3 * W * 40 : 3 * W * 41]
    for x, share in ((10, 0), (19, 0), (20, rim), (21, 1), (40, 1), (59, 1), (60, rim), (61, 0), (90, 0)):
        want = [share * t + (1 - share) * b for t, b in zip(TOP, BACK)]
        found = tuple(row[3 * x : 3 * x + 3])
        assert max(abs(a - b) for a, b in zip(found, want)) <= 2, f"{name}, column {x}: {found}, not {want}"


with tempfile.TemporaryDirectory() as work:
    cases = [(f"{m} {w}", WITHIN[w].format(MARKS[m])) for m in MARKS for w in WITHIN]
    cases += [(f"{m} over {n}", f"{MARKS[n]} {MARKS[m]}") for m in MARKS for n in MARKS]
    cases += [(f"{m} in {b}", MARKS[m], f"{b} W* n {PAGE} f", 1) for m in MARKS for b in BOXES]
    for finish in ("W f", "W* f*"):
        cases += [(f"{m} after {finish}", MARKS[m], f"{OUTLINE} {finish}") for m in MARKS]
    cases.append(("partly covered", "q 0 0 40 80 re W n /F sh Q", f"{COLOR} rg {OUTLINE} W f"))
    for count in (20, 200, 700):
        cases += [(f"{m} after {count} levels", f"{levels(count)} {MARKS[m]}") for m in MARKS]
        cases.append((f"{count} levels twice", f"{levels(count)} {levels(count)} {MARKS['fill']}"))
    # W* sees an empty clip where the nonzero fill sees two turns.
    cases.append(("different rules", f"0 g {PAGE} f", f"{COLOR} rg {OUTLINE} {OUTLINE} W* f"))
    # A clip around everything visible can be left out, its fill still matters.
    surrounding = "-2 -2 m 100 -2 l 100 82 l 45 90 l -2 82 l h"
    cases.append(("surrounding fill", "0 g 10 5 10 5 re f", f"{OUTLINE} W n {COLOR} rg {surrounding} W f"))
    cases.append(("clip inside the fill", WITHIN["in a second outline"].format("/F sh"), f"{OUTLINE} W f"))
    wrong = []
    for case in cases:
        try:
            check(work, sys.argv[1], *case)
        except AssertionError as e:
            wrong.append(str(e))
    assert not wrong, "\n".join(wrong)
    print(f"{len(cases)} pairs of marks within one clip, no backdrop between them")
