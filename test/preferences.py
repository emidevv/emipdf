#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""ExtGState blend mode alternatives use their PDF preference order."""

from pdfwriter import document, render
import sys
import tempfile


def picture(work, binary, entry, extra=()):
    code = ".25 .6 .75 rg 0 0 48 48 re f /G gs .8 .2 .3 rg .9 .4 .7 RG 5 w 10 5 33 33 re B"
    state = "/ExtGState << /G << " + entry + " >> >>"
    return render(work, binary, document(code, extra, state, size=(48, 48)), 48)


def modes(work, binary):
    for mode in (
        "Normal",
        "Multiply",
        "Screen",
        "Difference",
        "Luminosity",
        "Hue",
        "Saturation",
        "Color",
        "Darken",
        "Lighten",
        "Overlay",
        "HardLight",
        "SoftLight",
        "Exclusion",
        "ColorDodge",
        "ColorBurn",
    ):
        wanted = picture(work, binary, "/BM /" + mode)
        assert wanted, mode
        for array in ("[/" + mode + " /Normal]", "[/Unknown /" + mode + "]", "4 0 R"):
            extra = ["[5 0 R /Multiply]", "/" + mode]
            assert picture(work, binary, "/BM " + array, extra) == wanted, mode
    for value in ("[]", "[false /Normal]", "[/Unknown]", "[5 0 R]", "/Unknown"):
        assert picture(work, binary, "/BM " + value) is None
    print("48 blend preferences identical and 5 invalid or unknown preferences declined")


def reversals(work, binary):
    # Curves that turn back sharply, with the long spike of a miter or without it: an opacity takes its share of the same stroke.
    def page(side, join, opacity):
        code = f"/G gs {join} j 12 w 10 M 80 40 m {side} 30 46 50 50 80 70 c S"
        return render(work, binary, document(code, resources=f"/ExtGState << /G << /CA {opacity} >> >>"), 96)

    for join in (0, 1, 2):
        for side in ("60 41 20 40.5 10 40 c", "60 40 20 40 10 40 c"):
            full, half = page(side, join, 1), page(side, join, 0.5)
            assert max(abs(2 * h - 255 - f) for f, h in zip(full[2], half[2])) < 3, (join, side)
        assert page("60 40 20 40 10 40 c", join, 0.5) == page("10 40 l", join, 0.5) is not None
    print("Six strokes with sharp turns, opaque and translucent, passed")


def defaults(work, binary):
    baseline = picture(work, binary, "")
    for fields in (
        "/SA false /TK true",
        "/HT /Default /TR /Identity",
        "/BG2 /Default /UCR2 /Default /TR2 /Default",
        "/FL 100 /SM .02 /Name /Screen",
        "/TR2 /Identity",
        # They concern a printer, or thin lines by a part of a pixel.
        "/SA true /OP true /op true /OPM 1",
        "/HT /other /BG2 1",
        "/TK false /RI /Saturation",
    ):
        assert picture(work, binary, fields) == baseline
    for fields in ("/SA 1", "/TK 0", "/OP /true", "/SM 1.01", "/FL -1", "/TR /Gray", "/Other 1"):
        assert picture(work, binary, fields) is None
    resources = "/ExtGState << /G << /SA true >> /H << /SA false >> >>"
    for code in ("/G gs 0 0 12 12 re f", "q /G gs Q 0 0 12 12 re S", "/G gs /H gs 0 0 12 12 re S"):
        assert render(work, binary, document(code, resources=resources), 96)
    print("Eight neutral dictionaries, seven unsupported settings and three stroke adjustment scopes passed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        modes(work, sys.argv[1])
        reversals(work, sys.argv[1])
        defaults(work, sys.argv[1])
