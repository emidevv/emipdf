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
    box = stream("1000 0 0 0 750 750 d1 0 0 750 750 re f")
    boxes = (
        "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 750 750] /FontMatrix [.001 0 0 .001 0 0] /FirstChar 72 "
        "/LastChar 79 /Widths [1000 0 0 0 0 0 0 1000] /Encoding << /Differences [72 /H 79 /O] >> "
        "/CharProcs << /H 7 0 R /O 7 0 R >> /Resources << >> >>"
    )
    resources = (
        "/Font << /F 4 0 R /B 8 0 R >> /Pattern << /P 6 0 R >> /ExtGState << /M << /SMask << /S /Alpha /G 5 0 R >> >> "
        "/N << /SMask /None >> >>"
    )

    def draw(mode, transform="1 0 0 1", size=50, scale=100, prefix="", suffix="", font="F"):
        code = (
            "0 0 1 rg 1 0 0 RG 2 w " + prefix + f" BT /{font} {size} Tf {mode} Tr "
            f"{scale} Tz {transform} 12 16 Tm [(O) 20 (H)] TJ ET " + suffix
        )
        result = render(work, binary, document(code, [face, left, cell, box, boxes], resources, size=(100, 72)), 200)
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
    # An opaque repaint must reach every covered part of a pixel exactly once.
    # Mode 4 should leave no blue fringe, modes 5 and 6 the same red outline.
    green = "0 1 0 rg 0 0 100 72 re f 0 0 100 72 re W n 0 0 100 72 re f"
    for matrix in ("1 0 0 1", "1 .15 -.08 1", ".76 0 .22 .83"):
        inside, stroke, both, only = [draw(mode, matrix, suffix=green) for mode in range(4, 8)]
        assert inside and stroke and inside == only and stroke == both and inside != stroke
        assert all(r == b and g == 255 for r, g, b in colors(inside))
        assert (255, 0, 0) in colors(stroke) and all(r >= b for r, g, b in colors(stroke))
        assert (0, 255, 0) in colors(inside) & colors(stroke)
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

    # Nothing is seen through blanks, but where there is no letter at all there is no clip.
    def behind(text):
        code = f"q BT /F 50 Tf 12 16 Td {text} ET 0 1 0 rg 0 0 100 72 re f Q 0 0 1 rg 90 0 10 72 re f"
        return render(work, binary, document(code, [face], "/Font << /F 4 0 R >>", size=(100, 72)), 200)[2]

    assert behind("7 Tr ( ) Tj") == behind("5 Tr (  ) Tj") == behind("0 0 0 0 re W n") != behind("7 Tr () Tj")
    assert behind("7 Tr (O) Tj 0 Tr") == behind("7 Tr (O) Tj") != behind("0 Tr (O) Tj")
    # The procedure of a letter says itself how it paints. A mode can only hide it.
    for ink in ("", "/Pattern cs /P scn "):
        shown = [draw(mode, prefix=ink, font="B") for mode in range(8)]
        assert shown[3] == modes[3] != shown[0] and all(shown[mode] == shown[0] for mode in (1, 2, 4, 5, 6, 7))
    for bad in (-1, 1.5, 8, 40000):
        assert draw(bad) is None
    assert draw(2, "1 0 1 0") is None


def many(work, binary):
    """Letters in a pattern look the same in one text object and in as many as there are letters."""
    face = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>"
    cell = stream(
        "1 0 0 rg 0 0 2 3 re f 0 0 1 rg 2 0 1 3 re f",
        "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 3 3] /XStep 3 /YStep 3 "
        "/Matrix [.8 .6 -.6 .8 0 0] /Resources << >>",
    )
    places = [f"1 0 0 1 {i % 100 * 5} {i // 100 * 8} Tm ({chr(65 + i % 26)}) Tj" for i in range(6000)]
    resources = "/Font << /F 4 0 R >> /Pattern << /P 5 0 R >>"
    pictures = []
    for join in (" ", " ET BT "):
        code = "/Pattern cs /P scn /F 6 Tf BT " + join.join(places) + " ET"
        pictures.append(render(work, binary, document(code, [face, cell], resources, size=(500, 480)), 500))
    assert all(pictures) and len(set(pictures[0][2])) > 9
    assert max(abs(a - b) for a, b in zip(pictures[0][2], pictures[1][2])) <= 2


def procedures(work, binary):
    """A Type 3 glyph begins with the state of the text (ISO 32000-1, 9.6.5), and after d1 all is in one colour."""
    marks = "0 .1 m .6 .9 l .9 .1 l S q .05 w [] 0 d 0 .95 m 1 .95 l S Q .3 .4 .5 .3 re B"
    state = "/S gs 1 0 0 rg 0 .4 0 RG .2 w 1 J 2 j [.3 .25] .1 d "
    font = (
        "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 0 0] /FontMatrix [1 0 0 1 0 0] /FirstChar 65 /LastChar 66 "
        "/Widths [1 1] /Encoding << /Differences [65 /a /b] >> /CharProcs << /a 5 0 R /b 6 0 R >> "
        "/Resources << /Font << /F 4 0 R >> >> >>"
    )
    within = stream("1 0 d0 BT /F 1 Tf (A) Tj ET")
    form = stream(marks, "/Type /XObject /Subtype /Form /BBox [-9 -9 9 9]")
    resources = (
        "/Font << /F 4 0 R >> /XObject << /X 7 0 R >> "
        "/ExtGState << /S << /ca .8 /CA .3 >> /Same << /CA .8 >> >>"
    )
    for start, ink in ("1 0 d0", ""), ("1 0 0 0 1 1 d1", "/Same gs 1 0 0 RG"):
        glyph = stream(f"{start} {marks}")
        pictures = []
        for code in f"{ink} 60 0 0 60 12 10 cm /X Do", "BT /F 60 Tf 12 10 Td (A) Tj ET", "BT /F 60 Tf 12 10 Td (B) Tj ET":
            pictures.append(render(work, binary, document(state + code, [font, glyph, within, form], resources), 192)[2])
        for picture in pictures[1:]:
            assert max(abs(a - b) for a, b in zip(picture, pictures[0])) <= 1, start
    print("Type 3 glyphs began with the pen and the opacity of the text")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        check(work, sys.argv[1])
        procedures(work, sys.argv[1])
        many(work, sys.argv[1])
    print("Eight text modes, 16 pen or scale checks, three shared-edge transforms, 16 procedures, five refusals and 6000 patterned letters passed")
