#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Annotations that show nothing, the size of note icons, uncertain ones and metered references."""

from pdfwriter import document, render, stream
import sys
import tempfile


def fixture(notes, indirect):
    extra = [
        stream("1 0 0 rg 0 0 20 20 re f", "/Type /XObject /Subtype /Form /BBox [0 0 20 20] /Resources << >>"),
        "<< /W 0 >>",
        "[0 0 0 [3 1]]",
        "0",
    ]
    extra.extend("<< /Type /Annot /Rect [2 2 22 22] " + item + " >>" for item in notes)
    refs = " ".join(f"{i + 8} 0 R" for i in range(len(notes)))
    annots = f"[{refs}]"
    if indirect:
        extra.append(annots)
        annots = f"{3 + len(extra)} 0 R"
    return document("8 w [.02 .02] 0 d 0 12 m 24 12 l S", extra, size=(24, 24), options="/Annots " + annots)


def padded_references(work, binary):
    # One short target, many lookups. Include header padding, comments,
    # indirect aliases and the whitespace read past an integer.
    padding = " " * (1 << 20)
    comment = "%" + padding + "\n"
    for note, value in (
        ("/Subtype /Text /F 4 0 R", padding + "2"),
        ("/Subtype /Text /F 4 0 R", padding + "34"),
        ("/Subtype /Text /F 4 0 R", "2" + comment),
        ("/Subtype 4 0 R", comment + "/Popup"),
        ("/Subtype 4 0 R", padding + "/Link"),
    ):
        for count in (1, 300):
            annots = "/Annots [" + ("<< " + note + " >> ") * count + "]"
            data = document("0 0 20 20 re f", [value, "0"], options=annots)
            if value.endswith("34"):
                # Move the padding into the header without moving the xref.
                data = data.replace(b"4 0 obj\n" + padding.encode(), b"4" + padding.encode() + b" 0 obj\n")
            page = render(work, binary, data, 24)
            assert bool(page) == (count == 1), (note, count)
    print("Five padded reference types charged on every lookup")


def sizes(work, binary):
    """Lines in the picture of an annotation are as wide as those of a page with the same units."""
    code = ".002 w .1 .1 m .5 .4 l S 0 .02 .55 .5 re S .01 w [.03] 0 d .1 .5 m .5 .1 l S"
    boxed = "0 0 .6 .6"
    for matrix, place in ("", "100 0 0 100 10 10"), ("/Matrix [0 7 -7 0 3 5]", "0 100 -100 0 70 10"):
        form = stream(code, f"/Type /XObject /Subtype /Form /BBox [{boxed}] {matrix}")
        note = "<< /Type /Annot /Subtype /Stamp /Rect [10 10 70 70] /AP << /N 5 0 R >> >>"
        page = render(work, binary, document("", [note, form], options="/Annots [4 0 R]"), 96)
        plain = render(work, binary, document(f"q {place} cm {boxed} re W n {code} Q"), 96)
        assert page and max(abs(a - b) for a, b in zip(page[2], plain[2])) <= 1, matrix
    print("Lines in pictures of another size passed")


def generated(work, binary):
    def draw(note, code="", rotate=0):
        data = document(code, ["<< /Type /Annot " + note + " >>"], options="/Annots [4 0 R]", rotate=rotate)
        return render(work, binary, data, 96)

    def check(page, x, y, expected):
        k = (y * page[0] + x) * 3
        assert max(abs(a - b) for a, b in zip(page[2][k : k + 3], expected)) <= 2, (x, y, page[2][k : k + 3])

    def same(note, code, most=2):
        page, plain = draw(note), render(work, binary, document(code), 96)
        assert page and max(abs(a - b) for a, b in zip(page[2], plain[2])) <= most, note

    icon = "/Subtype /Text /Name /Comment /Rect [10 10 10 50] /C [1 0 0] /CA .5"
    page = draw(icon, rotate=90)
    for x, y, expected in (
        (50, 10, (128, 128, 128)),
        (52, 12, (255, 128, 128)),
        (56, 16, (128, 128, 128)),
        (67, 13, (255, 255, 255)),
    ):
        check(page, x, y, expected)
    assert draw(icon.replace("/CA .5", "/CA 7")) == draw(icon.replace("/CA .5", ""))
    assert draw(icon.replace("Comment", "Key")) == draw(icon.replace("Comment", "Note")) != draw(icon)

    usual, round_ = "24 56.5 72 56.5 24 28.5 72 28.5", "24 28.5 72 28.5 72 56.5 24 56.5"
    q = " /Rect [24 28 72 57] /QuadPoints [" + usual + "]"
    page = draw("/Subtype /Highlight /C [1 1 0] /CA .5" + q, "0 1 1 rg 0 0 96 80 re f")
    check(page, 45, 38, (0, 255, 128))
    check(page, 45, 60, (0, 255, 255))
    for kind, code in (("Underline", "24 29 48 1 re"), ("StrikeOut", "24 42 48 1 re")):
        same("/Subtype /" + kind + " /C [1 0 0]" + q, "1 0 0 rg " + code + " f")
        same("/Subtype /" + kind + q + " /ca .5 /BM /Screen", code + " f")
        same("/Subtype /" + kind + " /C [0 1 1 0]" + q, "0 1 1 0 k " + code + " f")
        turned = "/Subtype /" + kind + " /QuadPoints [20 10 20 58 48 10 48 58]"
        same(turned, ("46.5 10 1 48" if kind == "Underline" else "33.5 10 1 48") + " re f")
    for kind in ("Highlight", "Underline", "StrikeOut", "Squiggly"):
        note = "/Subtype /" + kind + " /C [0 0 1]" + q
        page = draw(note)
        assert page and page == draw(note.replace(usual, round_)) == draw(note.replace(usual, usual + " 1 2 3"))
        assert draw(note.replace(usual, "1 2 3")) == draw(note.replace("QuadPoints", "Quads")) == draw("/Subtype /Link")

    line = "/Subtype /Line /L [8 28 80 28] /C [0] /BS << /W 4 >>"
    same(line + " /Rect [0 0 0 0]", "4 w 8 28 m 80 28 l S")
    same(line + " /LL 20 /LLE 5 /LLO 3", "4 w 8 48 m 80 48 l 8 31 m 8 53 l 80 31 m 80 53 l S")
    same(line + " /LE [/Butt /Square] /IC [1 0 0]", "4 w 8 28 m 80 28 l 8 40 m 8 16 l S 1 0 0 rg 68 16 24 24 re B")
    same(
        line + " /LE [/RClosedArrow /OpenArrow]",
        "4 w 8 28 m 80 28 l S -23.2 46 m 8 28 l -23.2 10 l s 48.8 10 m 80 28 l 48.8 46 l S",
    )
    dots = " /BS << /S /D /D [6 3] /W 2 >>"
    shapes = {
        "Square": "25 29 46 26 re",
        "Circle /BS << /S /B /W 2 >>": None,
        "Polygon /Vertices [24 28 72 28 48 56 7]": "24 28 m 72 28 l 48 56 l h",
        "PolyLine /Vertices [8 28 80 28 80 56]": "8 28 m 80 28 l 80 56 l",
        "Ink /InkList [[8 28 80 28 9] [80 28 80 56] [1 2] 7]": "8 28 m 80 28 l 80 28 m 80 56 l",
    }
    for kind, path in shapes.items():
        note = "/Subtype /" + kind + " /Rect [24 28 72 56] /C [0 0 1]"
        page = draw(note + " /IC [1 0 0] /CA .5")
        inside = kind[0] not in "I" and "Line" not in kind
        check(page, 48, 40, (255, 128, 128) if inside else (255, 255, 255))
        if path:
            same(note + dots, "0 0 1 RG 2 w [6 3] 0 d " + path + " S")
            same(note + " /BE << /S /C >> /RD [3 3 3 3] /BS << /S /I /W 2 >>", "0 0 1 RG 2 w " + path + " S")
            same(note + " /Border [0 0 0]", "")
    # What is wider than its figure fills it.
    same("/Subtype /Square /Rect [24 28 72 56] /C [0 0 1] /BS << /W 99 >>", "0 0 1 rg 24 28 48 28 re f")
    page = draw("/Subtype /Circle /Rect [24 28 72 56] /C [0 0 1] /Border [0 0 99]")
    check(page, 48, 38, (0, 0, 255))
    check(page, 25, 25, (255, 255, 255))
    # Without rotation the box hangs down from its corner on a turned page as well.
    box = render(work, binary, document("24.5 56.5 27 47 re S", rotate=90), 96)
    note = "/Subtype /Square /Rect [24 28 72 56] /C [0] /F "
    assert box and draw(note + "16", rotate=90) == draw(note + "24", rotate=90) == box != draw(note + "8", rotate=90)
    for note in (
        line + " /Cap true /Contents (12 mm)",
        "/Subtype /FreeText /Rect [1 2 3 4] /Contents (a)",
        "/Subtype /Stamp",
    ):
        assert draw(note) is None, note
    empty = draw("/Subtype /Link")
    for note in ("Caret", "FileAttachment", "Sound", "Movie", "Screen", "Redact", "Watermark", "TrapNet", "Unknown"):
        assert draw("/Subtype /" + note + " /Rect [24 28 72 56] /C [1 0 0]") == empty, note
    print("Icons, markup, lines with ends, shapes and nine types without a look passed")


def crowd(work, binary):
    # One stamp for each pixel, and one stamp again and again, with others over it.
    side = 270
    colors = ("1 0 0", "0 1 0", "0 0 1")
    forms = [stream(c + " rg 0 0 7 7 re f", "/Subtype /Form /BBox [0 0 7 7]") for c in colors]
    stamp = "<< /Type /Annot /Subtype /Stamp /F 4 /Rect [%s] /AP << /N %d 0 R >> >>"
    picks = [(x * x + 3 * y) // 7 % 3 for y in range(side) for x in range(side)]
    notes = [stamp % (f"{i % side} {i // side} {i % side + 1} {i // side + 1}", 4 + k) for i, k in enumerate(picks)]
    refs = "[" + " ".join(f"{7 + i} 0 R" for i in range(len(notes))) + "]"
    page = render(work, binary, document("", forms + notes, size=(side, side), options="/Annots " + refs), side)
    wanted = b"".join(bytes(255 * (k == picks[(side - 1 - y) * side + x]) for k in range(3))
                      for y in range(side) for x in range(side))
    assert page and page[2] == wanted

    notes = [stamp % ("20 20 70 60", 4), stamp % ("30 30 50 50", 5)]
    refs = "[7 0 R " + "7 0 R " * 300000 + "8 0 R]"
    page = render(work, binary, document("", forms + notes, options="/Annots " + refs), 96)
    plain = document("1 0 0 rg 20 20 50 40 re f 0 1 0 rg 30 30 20 20 re f")
    assert page and page == render(work, binary, plain, 96)
    print("A stamp for each of 72,900 pixels and one 300,000 times passed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        generated(work, sys.argv[1])
        crowd(work, sys.argv[1])
        sizes(work, sys.argv[1])
        padded_references(work, sys.argv[1])
        appearance = "/AP << /N 4 0 R >>"
        hidden = "/Subtype /Text /F 6 " + appearance
        popup = "/Subtype /Popup /Parent 8 0 R /Open false"
        link = "/Subtype /Link /Border 6 0 R"
        style = "/Subtype /Link /Border [0 0 8] /BS 5 0 R"
        no_view = "/Subtype /Square /F 32 " + appearance
        for items in (
            [],
            [hidden],
            [hidden, popup],
            [no_view],
            [link],
            [style],
            [hidden, link, popup, style],
            ["/Subtype /Link /Border [0 0 7 0 R]"],
        ):
            for indirect in (False, True):
                page = render(work, sys.argv[1], fixture(items, indirect), 24)
                assert page and all(abs(v - 127.5) < 1 for v in page[2][8 * 72 : 16 * 72]), items
        # The borders of links are up to the viewer. Like most, show none.
        for border in ("", "/Border [0 0 1]", "/Border [0 0 99 0 R]", "/BS << /W 1 >>", "/BS << >>"):
            page = render(work, sys.argv[1], fixture([hidden, popup, "/Subtype /Link " + border], True), 24)
            assert page and all(abs(v - 127.5) < 1 for v in page[2][8 * 72 : 16 * 72]), border
        # The picture of a note fills the rectangle like any other.
        icon = fixture(["/Subtype /Text " + appearance], True).replace(b"/Rect [2 2 22 22]", b"/Rect [2 9 9  22]")
        page = render(work, sys.argv[1], icon, 24)
        assert page and page == render(
            work,
            sys.argv[1],
            document("q 8 w [.02 .02] 0 d 0 12 m 24 12 l S Q 1 0 0 rg 2 9 7 13 re f", size=(24, 24)),
            24,
        )
        # A flag for unknown types counts for no other, and nothing else is shown for a link.
        form = render(work, sys.argv[1], fixture(["/Subtype /Stamp " + appearance], True), 24)
        assert form and form != render(work, sys.argv[1], fixture([], True), 24)
        for shown in ("/Subtype /Stamp /F 1 ", "/Subtype /Stamp /F 4.0 ", "/Subtype /Link /BS << /W 9 >> ", "/F /Odd "):
            assert render(work, sys.argv[1], fixture([hidden, popup, shown + appearance], True), 24) == form, shown
        print("16 invisible annotation lists, 5 links, a note and 4 pictures with odd flags passed")
