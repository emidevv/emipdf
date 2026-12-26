#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Outline glyphs use the current user-space pen in every text matrix."""

from pdfwriter import document, render, stream
import sys
import tempfile


def check(work, binary):
    face = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
    left = stream(
        ".5 0 0 .5 0 0 cm 0 0 100 144 re f",
        "/Type /XObject /Subtype /Form /BBox [0 0 100 72] /Group << /S /Transparency >>",
    )
    cell = stream(
        "q .5 0 0 .5 0 0 cm 1 1 0 rg 0 0 8 16 re f Q",
        "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 8 8] /XStep 8 /YStep 8 /Resources << >>",
    )
    resources = (
        "/Font << /F 4 0 R >> /Pattern << /P 6 0 R >> /ExtGState << /M << /SMask << /S /Alpha /G 5 0 R >> >> "
        "/N << /SMask /None >> >>"
    )

    def draw(mode, transform="1 0 0 1", size=50, scale=100, prefix="", suffix=""):
        code = (
            "0 0 1 rg 1 0 0 RG 2 w " + prefix + f" BT /F {size} Tf {mode} Tr "
            f"{scale} Tz {transform} 12 16 Tm [(O) 20 (H)] TJ ET " + suffix
        )
        result = render(work, binary, document(code, [face, left, cell], resources, size=(100, 72)), 200)
        return result[2] if result else None

    modes = [draw(mode) for mode in range(8)]
    assert all(modes)
    assert modes[:4] == modes[4:]
    assert len(set(modes)) == 4 and modes[3] == b"\xff" * len(modes[3])
    for mode in (1, 2, 5, 6):
        assert modes[mode] == draw(mode, ".5 0 0 .5", 100)
        assert modes[mode] == draw(mode, "2 0 0 1", scale=50)
        assert modes[mode] != draw(mode, prefix="4 w")
        assert modes[mode] != draw(mode, prefix="[3 4] .5 d")

    def colors(data):
        return set(zip(data[::3], data[1::3], data[2::3]))

    assert (255, 0, 0) in colors(modes[1]) and (0, 0, 255) not in colors(modes[1])
    assert {(255, 0, 0), (0, 0, 255)} <= colors(modes[2])
    # Text that is shown and clips what follows is for the library. Text
    # that only clips shows that inside its outlines and nowhere else.
    green = "0 1 0 rg 0 0 100 72 re f 0 0 100 72 re W n 0 0 100 72 re f"
    for mode in (4, 5, 6):
        assert draw(mode, suffix=green) is None
    clipped = colors(draw(7, suffix=green))
    assert {(0, 255, 0), (255, 255, 255)} <= clipped and all(r == b and g == 255 for r, g, b in clipped)
    # The library cannot run a mask or a pattern while such a text is open.
    for ink in ("/M gs", "/Pattern cs /P scn /Pattern CS /P SCN"):
        for mode in (4, 5, 6):
            both = draw(mode, prefix=ink, suffix="/N gs " + green)
            assert both == draw(
                mode - 4, prefix=ink, suffix="/N gs BT 7 Tr 1 0 0 1 12 16 Tm [(O) 20 (H)] TJ ET " + green
            )
            assert {(0, 255, 0), (255, 255, 255)} < colors(both)
    for bad in (-1, 1.5, 8, 40000):
        assert draw(bad) is None
    assert draw(2, "1 0 1 0") is None
    print("Eight text modes, 16 pen or scale checks, two delayed clips and eight refusals passed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        check(work, sys.argv[1])
