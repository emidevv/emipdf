#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A drawing looks the same on the page itself, in a form, in a group and in forms in forms, whether their
text is short or so long that it is read as if it stood in the page. Usage: wrapped.py ENGINE"""

import sys
import tempfile
import zlib

from pdfwriter import document, render, stream

SIDE = 192
GROUP = "/Group << /S /Transparency >>"
ISOLATED = "/Group << /S /Transparency /I true >>"
KNOCKOUT = "/Group << /S /Transparency /K true >>"
KINDS = {"form": "", "group": GROUP, "isolated group": ISOLATED, "knockout group": KNOCKOUT}
FONT = (
    "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 10 10] /FontMatrix [.1 0 0 .1 0 0] /FirstChar 97 /LastChar 98 "
    "/Widths [10 10] /Encoding << /Differences [97 /a /b] >> /CharProcs << /a 5 0 R /b 6 0 R >> /Resources << >> >>"
)
RAMP = "/Function << /FunctionType 2 /Domain [0 1] /C0 [1 .9 0] /C1 [0 .2 1] /N 1 >>"
# The objects 4 to 9 of every page
SHARED = [
    FONT,
    stream("10 0 0 0 10 10 d1 0 0 8 8 re f"),
    stream("10 0 d0 0 .6 0 rg 0 0 8 4 re f .8 0 .4 rg 0 4 8 4 re f"),
    "<< /Type /OCG /Name (off) >>",
    "<< /Type /OCG /Name (on) >>",
    stream("0 g 0 0 96 80 re f 1 g 20 10 40 50 re f", f"/Subtype /Form /BBox [0 0 96 80] {GROUP}"),
]
CATALOG = "/OCProperties << /OCGs [7 0 R 8 0 R] /D << /OFF [7 0 R] >> >> "
NAMES = (
    "/Font << /F 4 0 R >> /ExtGState << /Half << /ca .5 /CA .5 >> /None << /ca 0 /CA 0 >> /Dark << /BM /Multiply >> "
    "/Shape << /ca .5 /AIS true >> /Masked << /SMask << /S /Luminosity /G 9 0 R >> >> >> /Properties << /Off 7 0 R /On 8 0 R >>"
)
MARKS = "10 10 30 24 re f 20 20 m 70 24 80 60 30 66 c h f* 12 60 m 60 50 l 84 72 l S 50 12 20 9 re B "

# Drawings that look different in such a group, as their marks are blended with others
APART = {
    "blended": ("isolated", "knockout"),
    "on own paper": ("knockout",),
    "opacity": ("knockout",),
    "masked": ("knockout",),
}

# What stands before the drawing, the drawing, what comes after it, and the drawing as it has to be written on
# the page itself where that is something else.
CASES = {
    "inherited": ("0 .3 .7 rg .9 .2 0 RG 3 w 1 J 1 j [7 4] 2 d", MARKS, "80 4 8 8 re B"),
    "changed": (".5 g 2 w", "1 0 0 rg 0 1 0 RG 5 w [3] 0 d " + MARKS, "80 4 8 8 re B"),
    "clips": (
        "6 6 m 90 10 l 80 74 l 14 70 l h 40 30 14 14 re W* n 0 .5 .2 rg",
        "q 8 8 70 50 re W n " + MARKS + "Q 60 40 30 30 re f 5 5 20 20 re W n",
        "0 0 96 12 re f",
    ),
    "unbalanced": (
        "q 1 0 0 rg 4 w",
        "Q Q 0 0 1 rg q q .5 0 0 .5 9 9 cm 0 1 0 rg " + MARKS,
        "2 2 9 9 re B Q 70 60 20 9 re f",
        "0 0 1 rg .5 0 0 .5 9 9 cm 0 1 0 rg " + MARKS,
    ),
    "letters": (
        "BT /F 12 Tf 3 Tc 80 Tz 4 Ts ET .3 0 .6 rg",
        "BT 10 20 Td (abba) Tj 5 Tc 0 20 Td [(a) -300 (b)] TJ",
        "BT 50 60 Td (ab) Tj ET",
        "BT 10 20 Td (abba) Tj 5 Tc 0 20 Td [(a) -300 (b)] TJ ET",
    ),
    "within a text": (
        "BT /F 9 Tf 20 50 Td (a) Tj",
        "0 0 1 rg " + MARKS,
        "(bab) Tj ET",
        "ET q 0 0 1 rg " + MARKS + "Q BT 29 50 Td",
    ),
    "layers": (
        "/OC /On BDC",
        "EMC EMC 1 0 0 rg 5 5 30 30 re f /OC /Off BDC 0 1 0 rg 20 20 30 30 re f",
        "0 0 1 rg 60 40 20 20 re f EMC",
        "1 0 0 rg 5 5 30 30 re f",
    ),
    "hidden": ("/OC /Off BDC", MARKS, "EMC 0 0 1 rg 60 40 20 20 re f"),
    "opacity": (".8 0 .2 rg", "/Half gs " + MARKS, "30 0 9 80 re f"),
    "blended": (".9 .8 .1 rg 0 0 60 60 re f", "/Dark gs 0 .6 .9 rg " + MARKS, "70 0 9 80 re f"),
    "on own paper": (
        ".9 .8 .1 rg 0 0 60 60 re f",
        ".7 .9 1 rg -5 -5 200 200 re f /Dark gs 0 .6 .9 rg " + MARKS,
        "70 0 9 80 re f",
    ),
    "masked": (".1 .6 .1 rg", ".8 0 0 .8 5 5 cm /Masked gs " + MARKS, "88 0 8 80 re f"),
    "compatible": ("0 .4 .4 rg", "BX 1 2 odd " + MARKS, "0 0 9 9 re f", MARKS),
    "unfinished": ("0 .4 .4 rg", MARKS + "3 3 20 20 re 1 0 0 rg", "0 0 9 9 re f", MARKS),
    "empty": ("0 .4 .4 rg", "", "0 0 9 9 re f"),
}


def form(text, fields="", big=False, box="0 0 96 80"):
    fields = f"/Type /XObject /Subtype /Form /BBox [{box}] {fields}"
    if not big:
        return stream(text, fields)
    # The added operations do nothing, and blocks without compression keep them long. The first piece in
    # which such a text is read ends within the drawing.
    idle = "q 1 0 0 1 0 0 cm Q\n"
    text = idle * ((524288 - len(text) // 2) // len(idle)) + text
    data = zlib.compress(text.encode(), 0)
    return f"<< {fields} /Filter /FlateDecode /Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream"


def page(contents, forms=(), other="", options=""):
    listed = " ".join(f"/X{i} {4 + len(SHARED) + i} 0 R" for i in range(len(forms)))
    names = f"{NAMES} {other} /XObject << {listed} >>"
    return document(contents, SHARED + list(forms), names, options=options, catalog=CATALOG)


def wrapped(text, big):
    """The drawing in forms: the objects and what the page has to say to have them drawn"""
    own = f"/Resources << {NAMES} >>"
    for name, fields in KINDS.items():
        yield name, [form(text, f"{own} {fields}", big)], "/X0 Do"
        yield name + " without resources", [form(text, fields, big)], "/X0 Do"
        quarter = form(text, f"{fields} /Matrix [.25 0 0 .25 0 0]", big)
        yield name + " of another size", [quarter], "q 4 0 0 4 0 0 cm /X0 Do Q"
        half = form(text, f"{fields} /Matrix [.5 0 0 .5 3 0]", big)
        inner = form("q 1 0 0 1 -3 0 cm /X0 Do Q", f"{fields} /Matrix [2 0 0 2 0 0]", False, "-100 -100 200 200")
        yield name + " in others", [half, inner, form("/X1 Do", fields, big)], "q /X2 Do Q"


def used():
    """Pages, and the same with forms that cut their marks, are drawn again or draw themselves"""
    ink, turned = "0 .4 .4 rg 2 w", ".9 .3 -.3 .9 10 -5"
    spots = [f"q .4 0 0 .4 {x} cm %s Q" for x in ("0 0", "44 3", "20 40")]
    for big in (False, True):
        for kind, fields in KINDS.items():
            name = f"{'long' if big else 'short'} {kind}"
            cut = form(MARKS, fields, big, "12 14 70 50")
            yield f"{name} with a small box", f"{ink} 12 14 58 36 re W n {MARKS}", f"{ink} /X0 Do", [cut]
            cut = form(MARKS, f"{fields} /Matrix [{turned}]", big, "12 14 70 50")
            yield f"turned {name}", f"{ink} {turned} cm 12 14 58 36 re W n {MARKS}", f"{ink} /X0 Do", [cut]
            plain, drawn = (ink + " " + " ".join(s % what for s in spots) for what in (MARKS, "/X0 Do"))
            yield f"{name} drawn again", plain, drawn, [form(MARKS, fields, big)]
            loop = [form(f"{MARKS} /X1 Do", fields, big), form("/X0 Do 0 0 1 rg 60 40 20 20 re f", fields, big)]
            yield f"{name} within itself", f"{ink} {MARKS} 0 0 1 rg 60 40 20 20 re f", f"{ink} /X0 Do", loop


def placed():
    """Pages, and the same with a form that is drawn at another place and size"""
    own, where = (1, 0.2, -0.3, 1, 2, 1), (1.4, 0, 0, 1.2, 10, 6)
    marks = "5 5 30 24 re f 20 20 m 60 24 60 50 30 48 c h f"
    for name, make in (("tiles", tiles), ("shades", shades)):
        there = make([round(v, 9) for v in concat(where, own)])
        at = " ".join(map(str, where))
        first = 4 + len(SHARED)
        wanted = page(f"q {at} cm /Pattern cs /P scn {marks} Q", [there], f"/Pattern << /P {first} 0 R >>")
        for big in (False, True):
            for kind, fields in KINDS.items():
                kind = f"{name}, {'long' if big else 'short'} {kind}"
                names = f"/Pattern << /P {first} 0 R >>"
                mine = form(f"/Pattern cs /P scn {marks}", f"{fields} /Resources << {names} >>", big)
                yield kind, wanted, page(f"q {at} cm /X1 Do Q", [make(own), mine])
                outside = page(f"/Pattern cs /P scn q {at} cm /X1 Do Q", [there, form(marks, fields, big)], names)
                yield kind + " chosen outside", wanted, outside


def crowd():
    """So many tiny marks that they are painted while the page is read"""
    return ".2 .5 .2 rg " + "".join(f"{i % 480 / 5} {i // 480 / 5} .1 .1 re f " for i in range(150000))


def mixed():
    """Pages, and the same with a mark in a form that is blended with the others as a whole"""
    mark = "0 .6 .9 rg 10 10 60 50 re f"
    for name, before in {"nothing": "", "a mark": ".9 .8 .1 rg 0 0 60 60 re f", "very many": crowd()}.items():
        wanted = page(f"{before} /Dark gs {mark}")
        for big in (False, True):
            for kind, fields in KINDS.items():
                title = f"{'long' if big else 'short'} {kind} blended with {name}"
                yield title, wanted, page(f"{before} /Dark gs /X0 Do", [form(mark, fields, big)])


def isolated():
    """Pages, and the same with marks in an isolated group that are blended with the others in it only"""
    blend = "/ExtGState << /Dark << /BM /Multiply >> >>"
    dark, mark = "/Dark gs ", "0 .6 .9 rg 10 10 60 50 re f "
    glyph = 4 + len(SHARED)
    own = f"/Resources << {blend} /Font << /T {glyph + 4} 0 R >> /Pattern << /P {glyph + 5} 0 R >> "
    own += f"/XObject << /X2 {glyph + 2} 0 R /X3 {glyph + 3} 0 R >> >>"
    cell = "/PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 6 6] /XStep 6 /YStep 6"
    dots = "".join(f"{72 + i % 23} {2 + i // 23} .4 .4 re f " for i in range(900))
    kinds = {
        "a mark": (dark + mark, mark),
        "tiny marks": (dots + dark + mark, dots + mark),
        "a form": (f"{dots} /X2 Do", dots + mark),
        "a group": (f"{dots} /X3 Do", dots + mark),
        "a glyph": (f"{dots} BT /T 10 Tf (a) Tj ET", dots + mark),
        "a pattern": (f"{dots} /Pattern cs /P scn 12 12 60 48 re f", dots + "0 .6 .9 rg 12 12 60 48 re f"),
    }
    for before, sizes in (("", (False, True)), (crowd(), (False,))):
        for name, (text, plain) in kinds.items():
            for big in sizes:
                forms = [
                    stream("10 0 d0 " + dark + mark),
                    form(text, f"{ISOLATED} {own}", big),
                    form(dark + mark, f"/Resources << {blend} >>"),
                    form(dark + mark, f"/Resources << {blend} >> {GROUP}"),
                    FONT.replace("5 0 R", f"{glyph} 0 R").replace("/Resources << >>", f"/Resources << {blend} >>"),
                    stream(dark + "0 .6 .9 rg 0 0 6 6 re f", f"{cell} /Resources << {blend} >>"),
                ]
                paper = f"{before} .9 .8 .1 rg 0 0 60 60 re f"
                title = f"{name} in {'a long' if big else 'an'} isolated group{' behind many' if before else ''}"
                yield title, page(f"{paper} {plain}"), page(f"{paper} /X1 Do", forms)


def pierced():
    """Pages, and the same with a knockout group in which a mark without any opacity makes a hole. One with an
    opacity of its shape covers a part of what lies below it, as everywhere."""
    before, box = "0 .3 .9 rg 0 0 96 40 re f", ".9 .2 0 rg 10 10 70 56 re f"
    wanted = page(f"{before} 0 0 96 80 re 24 20 40 12 re W* n {box}")
    for name, hole in ("fill", "24 20 40 12 re f"), ("line", "12 w 24 26 m 64 26 l S"):
        for big in (False, True):
            title = f"hole of a {name} in a {'long' if big else 'short'} knockout group"
            yield title, wanted, page(f"{before} /X0 Do", [form(f"{box} /None gs {hole}", KNOCKOUT, big)])
            for kind, fields in KINDS.items():
                outside = [form(f"{box} /None gs /X1 Do", KNOCKOUT, big), form(hole, fields)]
                yield f"{title}, {kind}", wanted, page(f"{before} /X0 Do", outside)
                inside = [form(f"{box} /X1 Do", KNOCKOUT, big), form(f"/None gs {hole}", fields)]
                yield f"{title}, state within {kind}", wanted, page(f"{before} /X0 Do", inside)
    faint = "/Shape gs 0 .7 0 rg 24 20 40 12 re f"
    for kind, fields in KINDS.items():
        inside = [form(f"{box} /X1 Do", KNOCKOUT), form(faint, fields)]
        yield f"faint shape within {kind}", page(f"{before} {box} {faint}"), page(f"{before} /X0 Do", inside)


def noted():
    """Pages, and the same with drawings in annotations that lie above each other"""
    first = 4 + len(SHARED)
    before, ink = ".9 .8 .1 rg 0 0 60 60 re f", "0 .4 .4 rg .9 .2 0 RG 3 w "
    others = ["1 0 0 rg 30 30 50 20 re f", "0 0 1 rg 40 20 9 50 re f"]
    for name, state in (("plain", ""), ("blended", "/Dark gs "), ("faint", "/Half gs ")):
        for kind, fields in KINDS.items():
            if name != "plain" and ("knockout" in kind or "isolated" in kind and name == "blended"):
                continue
            for sizes in ((False,) * 3, (False, True, False), (True, False, True)):
                texts = [others[0], state + ink + MARKS, others[1]]
                forms = [form(text, fields, big, "4 3 90 75") for text, big in zip(texts, sizes)]
                rest = "/Type /Annot /Subtype /Stamp /Rect [4 3 90 75]"
                notes = " ".join(f"<< {rest} /AP << /N {first + i} 0 R >> >>" for i in range(3))
                plain = " ".join(f"q 4 3 86 72 re W n {text} Q" for text in texts)
                title = f"{name} annotations as {kind}, {' '.join('long' if big else 'short' for big in sizes)}"
                drawn = page(before + " q 9 0 0 9 1 1 cm", forms, "", f"/Annots [{notes}]")
                yield title, page(f"{before} {plain}"), drawn
    for big in (False, True):
        for layer, seen in ((7, ""), (8, f"q 4 3 86 72 re W n {ink + MARKS} Q")):
            look = form(ink + MARKS, f"/OC {layer} 0 R", big, "4 3 90 75")
            title = f"{'long' if big else 'short'} annotation with a layer of its own, {'shown' if seen else 'hidden'}"
            drawn = page(before, [look], "", f"/Annots [<< {rest} /AP << /N {first} 0 R >> >>]")
            yield title, page(f"{before} {seen}"), drawn


def through():
    """Pages, and the same with a form that is drawn through several boxes, one after the other"""
    tiles = [(round(19.3 * x, 1), round(20.1 * y, 1), 19.3, 20.1) for x in (3, 0, 4, 1, 2) for y in (1, 3, 0, 2)]
    ink = "0 .4 .4 rg 2 w "
    cases = {
        "adjoin": (tiles, " ", [(0, 0, 96, 80)]),
        "adjoin in part": (tiles[:8] + tiles[16:], " ", [(38.6, 0, 38.6, 80), (0, 0, 19.3, 80)]),
        "lie apart": ([(4, 4, 30, 60), (40.5, 9, 9.2, 60), (60, 20, 30, 31)], " ", None),
        "overlap": ([(4, 4, 50, 60), (30, 9, 60, 60)], " ", None),
        "are the same": ([(4, 4, 50, 60)] * 3, " ", None),
        "have marks between them": (tiles, " 1 0 0 rg 30 30 9 9 re f ", None),
        "have another colour each": (tiles, " .5 0 .1 rg ", None),
        "have another place each": (tiles, " 1 0 0 1 2 1 cm ", None),
        "have a path between them": (tiles[:3], " 9 9 m 40 20 l 20 60 l h f ", None),
    }
    for name, (boxes, between, plain) in cases.items():
        for big in (False, True):
            for kind, fields in KINDS.items():
                forms = [form(MARKS, fields, big)]
                wanted, drawn = (
                    ink + between.join(f"q {' '.join(map(str, b))} re W n {what} Q" for b in v)
                    for what, v in ((MARKS, plain or boxes), ("/X0 Do", boxes))
                )
                title = f"{'long' if big else 'short'} {kind} through boxes that {name}"
                yield title, page(wanted + between), page(drawn + between, forms)
    # So many marks that some are painted before the form is drawn through the next box
    many = "\n".join(
        f"{i % 7 / 7:.1f} {i % 5 / 5:.1f} .5 rg {i % 192 / 2} {i // 192 % 160 / 2} .5 .5 re f" for i in range(60000)
    )
    boxes = "3 3 20 70 re", "30 9 20 70 re", "60 5 30 60 re"
    drawn = page(" ".join(f"q {box} W n /X0 Do Q" for box in boxes), [form(many)])
    yield "many marks through boxes", page(f"{' '.join(boxes)} W n {many}"), drawn


def concat(o, i):
    a, b, c, d, e, f = o
    return (
        a * i[0] + c * i[1],
        b * i[0] + d * i[1],
        a * i[2] + c * i[3],
        b * i[2] + d * i[3],
        a * i[4] + c * i[5] + e,
        b * i[4] + d * i[5] + f,
    )


def tiles(matrix):
    fields = "/PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 6 6] /XStep 6 /YStep 6 /Resources << >>"
    text = "1 .5 0 rg 0 0 3 3 re f 0 .5 1 rg 3 3 3 3 re f"
    return stream(text, f"{fields} /Matrix [{' '.join(map(str, matrix))}]")


def shades(matrix):
    shading = f"<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 40 0] /Extend [true true] {RAMP} >>"
    return f"<< /PatternType 2 /Matrix [{' '.join(map(str, matrix))}] /Shading {shading} >>"


def differs(a, b):
    if a is None or b is None or a[:2] != b[:2]:
        return 255
    return max(abs(x - y) for x, y in zip(a[2], b[2]))


def main(binary):
    count = wrong = 0
    with tempfile.TemporaryDirectory() as folder:

        def check(name, wanted, pdf):
            nonlocal count, wrong
            worst = differs(wanted, render(folder, binary, pdf, SIDE))
            count += 1
            if worst > 2:
                wrong += 1
                print(f"{name}: {worst} levels from the page without forms")

        for case, (before, text, after, *plain) in CASES.items():
            wanted = render(folder, binary, page([before, f"q {plain[0] if plain else text} Q", after]), SIDE)
            alone = {}
            for big in (False, True):
                for name, forms, call in wrapped(text, big):
                    pdf = page([before, call, after], forms)
                    if name.split()[0] in APART.get(case, ()):
                        # It is the same whether its text is long or not.
                        check(f"{case}, {name}", alone.setdefault(name, render(folder, binary, pdf, SIDE)), pdf)
                    else:
                        check(f"{case}, {'long' if big else 'short'} {name}", wanted, pdf)
        for name, plain, text, forms in used():
            check(name, render(folder, binary, page(plain), SIDE), page(text, forms))
        for name, plain, pdf in [*placed(), *mixed(), *isolated(), *pierced(), *noted(), *through()]:
            check(name, render(folder, binary, plain, SIDE), pdf)
    if wrong:
        raise SystemExit(f"{wrong} of {count} pages with forms look different")
    print(f"{count} pages with forms look like those without")


if __name__ == "__main__":
    main(sys.argv[1])
