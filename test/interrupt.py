#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Short interruptions inside much longer uniform graphics programs."""

import sys
import tempfile
from pathlib import Path
from pdfwriter import document, render


def runs(n=18000):
    first = ".2 .2 .2 rg 1 1 1 1 re f\n" * n
    second = ".2 .9 .2 rg 90 60 1 1 re f\n" * n
    for extra in ("", "0 0 1 RG", "1 0 0 rg 10 5 72 44 re f", "q 0 g 18 18 11 11 re f Q"):
        yield extra, document(first + extra + "\n" + second)
    first = "BT /F .4 Tf 1 1 Td (Test 1) Tj ET\n" * n
    second = "BT /F .4 Tf 91 61 Td (Test 2) Tj ET\n" * n
    font = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    for extra in ("", "0 0 1 RG", ".001 Tc", ".01 Tw 75 Tz 2 Ts", "BT /F 26 Tf 31 16 Td (X) Tj ET"):
        yield extra, document(first + extra + "\n" + second, [font], "/Font << /F 4 0 R >>")


def defaults(work, binary):
    # Alpha interpreted as opacity is the initial state, including in
    # the presence of a nontrivial fill alpha or a saved graphics state.
    # As shape it gives the same marks, except in a knockout group.
    code = "0 0 1 rg 0 0 16 16 re f q /G gs 1 0 0 rg 0 0 12 16 re f Q"

    def run(option):
        state = "<< /Type /ExtGState /ca .25 " + option + " >>"
        data = document(code, [state, "false"], "/ExtGState << /G 4 0 R >>", size=(16, 16))
        return render(work, binary, data, 16)

    original = run("")
    assert original and original[2][:3] == bytes([64, 0, 191])
    for default in ("/AIS false", "/A#49S 5 0 R", "/OP false /op false /AIS false", "/AIS true"):
        assert run(default) == original, default
    for unsupported in ("/AIS /false", "/AIS 0"):
        assert run(unsupported) is None, unsupported
    print("Four alpha-source states and two rejected states passed")


def pens(work, binary):
    # A saved state changes the first mark only. The second keeps the
    # original dash, including its nonzero phase.
    prefix = "2 w [6 2] 1 d 0 0 .4 RG q "
    marks = " .8 .15 -.1 .85 8 8 cm 8 10 m 38 57 l 50 9 l 91 45 l S Q 3 2 m 93 2 l S"

    def run(command, settings=""):
        extra = ["<< " + settings + " >>", "5.5", "[8 0 R 2 3]", "1.5", "7", "[6 0 R 7 0 R]"]
        pdf = document(prefix + command + marks, extra, "/ExtGState << /G 4 0 R >>")
        return render(work, binary, pdf, 144)

    cases = [
        ("/LW 0 /D [[] 0]", "0 w [] 0 d"),
        ("/LW 6.25", "6.25 w"),
        ("/LC 2 /LJ 1 /LW 5", "2 J 1 j 5 w"),
        ("/LW 4 /D [[3 1 5] 20]", "4 w [3 1 5] 20 d"),
        ("/L#57 5 0 R /D 9 0 R /LC 1", "5.5 w [7 2 3] 1.5 d 1 J"),
        ("/LW 7 /ML 1.1 /LJ 0 /D [[] 0]", "7 w 1.1 M 0 j [] 0 d"),
        ("/D [[2] -1]", "[2] 3 d"),
        ("/D [[6 2] -9]", "[6 2] 7 d"),
    ]
    for cap in range(3):
        for join in range(3):
            settings = f"/LW 5 /LC {cap} /LJ {join} /ML 7 /D [[] 0]"
            cases.append((settings, f"5 w {cap} J {join} j 7 M [] 0 d"))
    for settings, ops in cases:
        expected = run(ops)
        assert expected and run("/G gs", settings) == expected, settings
    invalid = (
        "/LW -1",
        "/LW /wide",
        "/LC 1.25",
        "/LJ 3",
        "/ML .5",
        "/D 1",
        "/D [1 0]",
        "/D [[2]]",
        "/D [[2] 0 1]",
        "/D [[0 0] 0]",
        "/D [[3 -1] 0]",
        "/D [[100 0 R] 0]",
    )
    for settings in invalid:
        assert run("/G gs", settings) is None, settings
    print(len(cases), "dictionary pens matched operators and", len(invalid), "invalid pens declined")


def check(binary, n):
    with tempfile.TemporaryDirectory() as work:
        defaults(work, binary)
        pens(work, binary)
        for extra, pdf in runs(n):
            output = render(Path(work), binary, pdf, 96, 60)
            assert output and output[:2] == (96, 80), extra
            rgb = output[2]
            if not extra:
                before = rgb
            elif extra == "0 0 1 RG":
                assert before == rgb
            elif extra.startswith("1 0 0 rg"):
                assert rgb[(60 * 96 + 20) * 3 :][:3] == bytes([255, 0, 0])
            elif extra.startswith("q "):
                assert rgb[(60 * 96 + 20) * 3 :][:3] == bytes([0, 0, 0])
            elif extra.startswith("BT "):
                assert before != rgb
    print("9 graphics and text runs passed,", 2 * n, "records each")


if __name__ == "__main__":
    check(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 18000)
