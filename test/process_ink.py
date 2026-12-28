#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Process-color selection, initial values and graphics state lifetime."""

from pdfwriter import document, render
import sys
import tempfile


def check(work, binary):
    def draw(code, extra=""):
        resources = "/ColorSpace << /Process /DeviceCMYK " + extra + " >>"
        img = render(work, binary, document(code, resources=resources, size=(32, 32)), 32)
        return img and img[2]

    fills = " 0 0 32 32 re f"
    stroke = " 10 w 0 16 m 32 16 l S"
    for components, rgb in (
        ("0 0 0 0", (255, 255, 255)),
        ("0 0 0 1", (35, 31, 32)),
        ("0 1 0 0", (236, 0, 140)),
        ("1 0 0 0", (0, 174, 239)),
        ("0 0 1 0", (255, 242, 0)),
        (".3 .18 .27 .24", (144, 153, 147)),
    ):
        expected = draw(components + " k" + fills)
        assert expected and max(abs(x - y) for x, y in zip(expected, rgb)) <= 2
        for space in ("/DeviceCMYK", "/Process"):
            assert draw(space + " cs " + components + " scn" + fills) == expected
            assert draw(space + " CS " + components + " SC" + stroke) == draw(components + " K" + stroke)
        assert draw(components + " k q 1 0 0 rg Q" + fills) == expected
    assert draw("/Process cs" + fills) == draw("0 0 0 1 k" + fills)
    assert draw("2 -1 0 0 k" + fills) == draw("1 0 0 0 k" + fills)
    assert draw("0 0 0 1 k" + fills, "/DefaultCMYK /DeviceCMYK") == draw("0 0 0 1 k" + fills)
    for colors in ("1 0 0 0 K 1 0 0 rg", "0 1 0 0 K 0 1 0 rg", "1 0 0 0 k 1 0 0 RG"):
        path = " 2 w 4 4 24 24 re "
        pair = draw(colors + path + "B")
        assert pair and pair == draw(colors + path + "f" + path + "S")
    solid = draw("0 1 0 0 K" + stroke)
    assert solid and draw("0 1 0 0 K [2 0] 0 d" + stroke) == solid
    assert draw("0 1 0 0 K 2 J [2 0] 0 d" + stroke) == solid
    # With too few numbers the color stays as it is.
    assert draw("/Process cs 0 1 0 0 scn 0 0 0 scn" + fills) == draw("0 1 0 0 k" + fills)
    for code in ("0 0 0 k", "0 0 /X 0 K"):
        assert draw(code) is None
    print("Six process colors, 30 equivalent selections, defaults, clamping, mixed pairs, zero gaps and two refusals passed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        check(work, sys.argv[1])
