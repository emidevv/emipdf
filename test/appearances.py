#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Place stored annotation appearances in page space after the page marks."""

from pdfwriter import document, render, stream
import sys
import tempfile


def fixture(notes, rotate=0, contents=True, catalog=""):
    # The left half of this translated, rotated form becomes the bottom
    # half of the annotation when its transformed box is fitted to Rect.
    shape = stream(
        "1 0 0 rg 10 7 5 20 re f",
        "/Type /XObject /Subtype /Form /BBox [10 7 20 27] /Matrix [0 3 -2 0 170 8] /Resources << >>",
    )
    stamp = stream("0 1 0 rg -5 -5 22 22 re f", "/Type /XObject /Subtype /Form /BBox [0 0 12 12] /Resources << >>")
    appearances = "<< /N << /Enabled 5 0 R /Off 4 0 R >> >>"
    root = "<< /Type /Catalog /Pages 2 0 R " + catalog + " >>"
    extra = [shape, stamp, appearances, root, "8"]
    extra.extend("<< /Type /Annot " + n + " >>" for n in notes)
    links = " ".join(f"{i + 9} 0 R" for i in range(len(notes)))
    extra.append("[" + links + "]")
    page = "0 0 1 rg 0 0 48 40 re f 1 1 1 1 re W n 3 0 0 4 1 4 cm"
    pdf = document(
        page if contents else [], extra, size=(48, 40), rotate=rotate, options=f"/Annots {len(extra) + 3} 0 R"
    )
    if not contents:
        pdf = pdf.replace(b"/Contents []", b" " * 12)
    return pdf.replace(b"/Root 1 0 R", b"/Root 7 0 R")


def layers(work, binary):
    catalog = "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [5 0 R 6 0 R 7 0 R] /D << /OFF [6 0 R] >> >> >>"
    groups = [
        "<< /Type /OCG /Name (A) >>",
        "<< /Type /OCG /Name (B) >>",
        "<< /Type /OCG /Name (C) /Usage << /View << /ViewState /OFF >> >> >>",
    ]
    mark = "0 0 1 rg 10 10 20 20 re f"

    def membership(fields, parts=()):
        data = document(
            "/OC /Layer BDC " + mark + " EMC",
            [catalog, *groups, "<< /Type /OCMD " + fields + " >>", "[/Not 9 0 R]", *parts],
            "/Properties << /Layer 8 0 R >>",
        )
        return render(work, binary, data.replace(b"/Root 1 0 R", b"/Root 4 0 R"), 96)

    def draw(expr, parts=()):
        return membership("/VE " + expr, parts)

    white = render(work, binary, document(""), 96)
    blue = render(work, binary, document(mark), 96)
    assert white and blue and white != blue
    # A single group has the same policy with and without brackets.
    for policy in ("", "AnyOn", "AllOn", "AnyOff", "AllOff"):
        key = "/P /" + policy if policy else ""
        for group, on in (("5 0 R", True), ("6 0 R", False), ("7 0 R", False)):
            expected = blue if on != policy.endswith("Off") else white
            for entry in (group, "[" + group + "]"):
                assert membership(key + " /OCGs " + entry) == expected, (policy, entry)
        expected = white if policy.startswith("All") else blue
        assert membership(key + " /OCGs [5 0 R 6 0 R]") == expected, policy
    assert membership("/OCGs 5 0 R /P /AllOff /VE [/Not 6 0 R]") == blue
    for rule in (
        "[/And 5 0 R [/Not 6 0 R] [/Not 7 0 R]]",
        "[/Not [/And 5 0 R 6 0 R]]",
        "[/And 5 0 R]",
        "[/Or null 5 0 R]",
        # What is no rule hides nothing.
        "[/Not 5 0 R 6 0 R]",
        "[/Unknown 6 0 R]",
        "[]",
        "6 0 R",
        "99 0 R",
        "[/And 6 0 R 9 0 R]",
        "[/Not " * 1000 + "5 0 R" + "]" * 1000,
    ):
        assert draw(rule) == blue, rule[:80]
    for rule in (
        "[/Or 6 0 R [/Not 5 0 R] 7 0 R]",
        "[/Not [/Or 5 0 R 6 0 R]]",
        "[/And 5 0 R 6 0 R]",
        "[/Not 5 0 R]",
        "[/Not " * 1001 + "5 0 R" + "]" * 1001,
        "[/Or" + " 6 0 R" * 200000 + "]",
    ):
        assert draw(rule) == white, rule[:80]
    # Each rule quotes the next one twice.
    chain = [f"[/{('Or', 'And')[i % 2]} {i + 11} 0 R {i + 11} 0 R]" for i in range(5000)]
    for last, picture in ((5, blue), (6, white)):
        assert draw("10 0 R", [*chain, f"[/And {last} 0 R]"]) == picture

    # Sections in each other, whatever is in them. What is hidden is hidden to the end of the one that hides it.
    def nested(code):
        data = document(code, [catalog, *groups], "/Properties << /On 5 0 R /Off 6 0 R >>")
        return render(work, binary, data.replace(b"/Root 1 0 R", b"/Root 4 0 R"), 96)

    deep = 100000
    red = "1 0 0 rg 0 0 50 50 re f "
    many = "/Span << /ActualText (a) >> BDC /P BMC /OC /On BDC " * deep
    assert nested(many + mark) == blue
    assert nested(many + "/OC /Off BDC /OC /On BDC /P BMC " + red + "EMC EMC " + red + "EMC " + mark) == blue
    assert nested("/OC /Off BDC " + many + red + "EMC " * (3 * deep) + red + "EMC " + mark + " EMC EMC") == blue


def procedure(work, binary):
    face = (
        "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1000 1000] "
        "/FontMatrix [.001 0 0 .001 0 0] /FirstChar 65 /LastChar 65 "
        "/Widths [1000] /Encoding << /Differences [65 /A] >> "
        "/CharProcs << /A 5 0 R >> /Resources << >> >>"
    )
    glyph = stream("1000 0 0 0 1000 1000 d1 0 0 500 1000 re f")

    def draw(code):
        data = document("BT /F 16 Tf 10 20 Td " + code + " ET", [face, glyph], "/Font << /F 4 0 R >>")
        return render(work, binary, data, 96)

    normal = draw("(A) Tj")
    assert normal and normal == draw("1 Tr (A) Tj") == draw("2 Tr (A) Tj")
    moved = draw("16 0 Td (A) Tj")
    assert moved and moved != normal and moved == draw("3 Tr (A) Tj 0 Tr (A) Tj")
    # It is no part of a clip.
    assert draw("4 Tr (A) Tj 16 0 Td (A) Tj ET 0 0 1 rg 0 0 96 80 re f BT") == draw(
        "(A) Tj 16 0 Td (A) Tj ET 0 0 1 rg 0 0 96 80 re f BT"
    )
    assert draw("7 Tr (A) Tj") == normal


def check(work, binary):
    layers(work, binary)
    procedure(work, binary)
    note = "/Subtype /Stamp /Rect [8 0 R 4 40 28] /AP << /N 4 0 R >>"
    button = "/Subtype /Widget /Rect [12 8 24 20] /AP 6 0 R /AS /Enab#6ced"
    red = "1 0 0 rg 8 4 32 12 re f "
    green = "0 1 0 rg 12 8 12 12 re f "
    for rotation in (0, 90, 180, 270):
        for contents in (False, True):
            for notes, code in (([note], red), ([note, button], red + green), ([button, note], green + red)):
                background = "0 0 1 rg 0 0 48 40 re f " if contents else ""
                plain = document(background + code, size=(48, 40), rotate=rotation)
                expected = render(work, binary, plain, 96)
                actual = render(work, binary, fixture(notes, rotation, contents), 96)
                assert expected and actual == expected, (rotation, contents, code)
    blue = "0 0 1 rg 0 0 48 40 re f "
    # NoRotate turns the picture back about the upper left corner of the
    # rectangle. Its lower half is red. NoZoom is about the magnification of
    # the page and changes nothing.
    for flags, rotation, code in (
        (8, 0, "8 4 32 12"),
        (16, 0, "8 4 32 12"),
        (16, 90, "20 28 12 32"),
        (24, 90, "20 28 12 32"),
        (24, 180, "-24 40 32 12"),
        (256, 0, "8 4 32 12"),
    ):
        plain = document(blue + "1 0 0 rg " + code + " re f", size=(48, 40), rotate=rotation)
        assert render(work, binary, fixture([note + f" /F {flags}"], rotation), 96) == render(
            work, binary, plain, 96
        ), (flags, rotation)
    alone = render(work, binary, fixture([note]), 96)
    for nothing in (button.replace("Enab#6ced", "Missing"), note.replace("40 28", "8 28"), note + " /F 2"):
        assert render(work, binary, fixture([note, nothing]), 96) == alone, nothing
    # What is no layer hides nothing.
    for layer in ("/OC << >>", "/OC << /Type /OCMD /VE [/Not] >>", "/OC 99 0 R"):
        for settings in ("", "/OCProperties << /D << >> >>"):
            assert render(work, binary, fixture([note, note + " " + layer], catalog=settings), 96) == alone
    # Without its state, a picture or a place nothing is shown, and an unknown flag does not matter.
    for silent in (
        button.split("/AS")[0],
        button.replace("6 0 R", "<< /N << /Off << >> >> >>"),
        note.replace(" 28]", "]"),
        note.replace("/Rect", "/Place"),
        note.replace("4 0 R", "<< /On 4 0 R >>"),
        note.replace("4 0 R", "<< >>").replace("Stamp", "Link"),
        note + " /F -1",
        note + " /F 1",
    ):
        assert render(work, binary, fixture([note, silent]), 96) == alone, silent
    for uncertain in (note.replace("4 0 R", "99 0 R"), note.split("/AP")[0]):
        assert render(work, binary, fixture([note, uncertain]), 96) is None, uncertain
    # A field without a value has nothing to show when all are drawn anew.
    assert render(work, binary, fixture([note, button], catalog="/AcroForm << /NeedAppearances true >>"), 96) == alone
    assert render(work, binary, fixture([button], catalog="/AcroForm << /XFA [] >>"), 96) == render(
        work, binary, fixture([button]), 96
    )
    print("Fitted, reordered, fixed and empty appearances, layers and procedures passed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        check(work, sys.argv[1])
