#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Marks without a width, thousands of them on one letter: more make no difference, but what comes after them does."""

from fontwriter import *
import sys
import tempfile

SHADING = "<< /ShadingType 2 /ColorSpace /DeviceGray /Coords [0 0 99 0] /Function << /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [.8] /N 1 >> >>"
RESOURCES = f"/Font << /F 4 0 R >> /ExtGState << /A << /ca .5 /CA .5 >> >> /Pattern << /S << /PatternType 2 /Shading {SHADING} >> >>"
WAYS = {
    "filled": "",
    "tiny": "/F .8 Tf",
    "half opaque": "/A gs",
    "outlined": "1 Tr .7 w",
    "dashed": "1 Tr .7 w [3 2] 0 d",
    "filled and outlined": "2 Tr .7 w .4 g .4 G",
    "in two colors": "2 Tr 14 w 2 J .7 g [6 999] 995 d",  # the first glyph has a dash in the box of the second
    "shaded": "/Pattern cs /S scn",
    "outlined with a shading": "1 Tr 2 w /Pattern CS /S SCN",
}


def picture(text):
    pdf = document(f"BT /F 80 Tf 7.3 22.6 Td {text} ET", FONT, RESOURCES, size=(99, 99))
    drawn = render(directory, sys.argv[1], pdf, 99)
    if not drawn:
        sys.exit("no picture")
    return drawn[2]


def same(a, b):
    return max(abs(x - y) for x, y in zip(a, b)) <= 1


FONT = composite(truetype(16), extra="/W [1 [0 0 0 0 0]]")
marks = lambda count: "<0001%s> Tj" % ("000200030004" * count)
with tempfile.TemporaryDirectory() as directory:
    for name, way in WAYS.items():
        some, more = picture(f"{way} {marks(4000)}"), picture(f"{way} {marks(9000)}")
        if not same(some, more) or same(some, picture(f"{way} <0001> Tj")):
            sys.exit(f"{name}: more marks look different")
        for change in "1 0 0 rg 1 0 0 RG", "3 0 Td":
            over = f"{way} {marks(9000)} {change} <0002> Tj"
            if same(some, picture(over)) or not same(picture(over), picture(over.replace(marks(9000), marks(4000)))):
                sys.exit(f"{name}: a mark after them is lost")
    # In two colors the last one is on top of the others.
    turns = lambda *v: picture(WAYS["in two colors"] + " <%s> Tj" % "".join("%04x" % code * count for code, count in v))
    last = turns((2, 3000), (1, 3000), (2, 1))
    if not same(last, turns((2, 2000), (1, 2000), (2, 1))) or same(last, turns((2, 2000), (1, 2000))):
        sys.exit("the last mark is not on top")
    clipped = lambda count: picture(f"7 Tr {marks(count)} ET .5 g 0 0 99 99 re f BT")
    # Also in a string of more than a megabyte
    if not same(picture(marks(250000)), picture(marks(9000))) or not same(clipped(3), clipped(5000)):
        sys.exit("a long string of marks looks different")
print(f"Marks on one letter in {len(WAYS)} ways: thousands more change nothing, and what follows is seen")
