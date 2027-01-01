#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exchange the operands of a clip, or exercise deep clip stacks.

clip_fill.py BINARY --chains [DEPTH [REFERENCE]] checks equivalent
paint operations and prints CPU costs for eight generated stack types.
Use --ordinary [COUNT [REFERENCE]] for words, pictures and forms.
Use --frames for shared curved clips or --mixed for partial paints and restores.
"""

from pdfwriter import document, render
from brushes import shading
import sys
import tempfile


def check(work, binary):
    bank = "/ExtGState << /G << /ca .6 >> >> /Pattern << /P 4 0 R >>"

    def draw(code):
        pdf = document("0 .5 .25 rg 0 0 48 48 re f " + code, shading(2), bank, size=(48, 48))
        picture = render(work, binary, pdf, 96)
        assert picture, code
        return picture[2]

    count = 0
    boundary = "3 3 42 42 re W n "
    for clip, fill in (("W", "f"), ("W*", "f*")):
        for path in ("1 2 m 40 14 l 28 44 l h 13 12 10 5 re ", "4 4 m 53 5 41 68 20 40 c 2 14 l h "):
            # On whole pixels, which a rectangular clip always takes.
            for rect in ("0 0 48 48 re ", "36.5 31.5 -26.5 -22 re "):
                for ink in ("1 0 0 rg ", "/G gs 0 0 1 rg ", "/Pattern cs /P scn "):
                    a = draw(boundary + ink + path + clip + " n " + rect + "f")
                    b = draw(boundary + ink + rect + "W n " + path + fill)
                    assert max(abs(x - y) for x, y in zip(a, b)) <= 1, (path, rect, ink)
                    count += 1
    # The clip retains the CTM of W, even when the fill later changes it.
    a = draw(".5 0 0 .5 0 0 cm 4 4 m 84 10 l 10 82 l h W n 2 0 0 2 0 0 cm 1 0 0 rg 4 5 28 35 re f")
    b = draw("4 5 28 35 re W n 1 0 0 rg 2 2 m 42 5 l 5 41 l h f")
    assert a == b
    count += boxes(work, binary) + mosaics(work, binary)
    print(count + 1, "clip intersections with parity, CTM changes, patterns and alpha passed")


def boxes(work, binary):
    """A box in nothing but boxes takes all pixels that it touches, whatever is painted before and behind it."""
    from pdfwriter import stream

    curve, dot = "4 4 m 53 5 41 68 20 40 c 2 14 l h f ", "40 4 2 2 re f "
    outer = "q 2.2 2.2 43.1 43.3 re W n "
    states = "/ExtGState << /G << /ca .6 >> /M << /BM /Multiply >> >>"
    ways = ["q %s Q", "q %s 0 0 1 rg 14 0 8 48 re f Q"]
    ways += [outer + "%s Q", outer + dot + "%s Q", outer + dot + "Q " + outer + "%s Q"]
    ways += [outer + state + "%s Q" for state in ("/G gs ", "/M gs ", dot + "/G gs ")]
    ways += [outer + dot + "/F Do Q", outer + dot + "/G gs /F Do Q", outer + "/F Do 0 0 1 rg /F Do Q"]
    for way in ways:
        pictures = []
        for box in "9.3 8.2 29.75 29.8", "9 8 30 30":
            x, y, right, top = map(float, box.split())
            behind = "%g %g %g %g re W n 1 0 0 rg " % (x, y, right - x, top - y) + curve
            form = stream(curve, "/Type /XObject /Subtype /Form /BBox [%s] /Resources << >>" % box)
            code = "0 .5 .25 rg 0 0 48 48 re f 1 0 0 rg " + (way % behind if "%s" in way else way)
            pdf = document(code, [form], states + " /XObject << /F 4 0 R >>", size=(48, 48))
            pictures.append(render(work, binary, pdf, 96)[2])
        assert max(abs(x - y) for x, y in zip(*pictures)) <= 1, way
    return len(ways)


def mosaics(work, binary):
    """Boxes that touch and cut larger paint leave no seam, however many they are."""
    from pdfwriter import stream

    ink, side = (0, 0, 255), 131
    form = stream("-1 -1 3 3 re f", "/Type /XObject /Subtype /Form /BBox [0 0 1 1]")
    inner = stream("0 0 1 1 re W n -1 -1 3 3 re f", "/Type /XObject /Subtype /Form /BBox [-1 -1 2 2]")
    ways = ["{x:.4f} {y:.4f} {w} {w} re W n 0 0 96 96 re f", "{w} 0 0 {w} {x:.4f} {y:.4f} cm /F Do"]
    for n in 9, 60:
        for way in *ways, ways[1].replace("F", "G"):
            places = [(3 + i % n * 90 / n, 3 + i // n * 90 / n) for i in range(n * n)]
            code = "0 0 1 rg " + "\n".join("q " + way.format(x=x, y=y, w=90 / n) + " Q" for x, y in places)
            pdf = document(code, [form, inner], "/XObject << /F 4 0 R /G 5 0 R >>", (96, 96))
            picture = render(work, binary, pdf, side)
            assert picture, (way, n)
            rows = [picture[2][3 * (side * y + 5) : 3 * (side * y + side - 5)] for y in range(5, side - 5)]
            assert set(rows) == {bytes(ink) * (side - 10)}, (way, n)
    return 6


def stacks(depth):
    """Equivalent ways of using a deep clip, including a nonrectangular ancestor."""
    from math import cos, sin, tau
    from pdfwriter import stream

    font = "/Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> >>"
    resources = font + " /ExtGState << /M << /BM /Multiply >> /N << /BM /Normal >> >>"

    def polygon(i, x, y, r, n):
        pts = []
        for j in range(n):
            t = (i * 0.011 + j * tau / n) * (-1 if i % 7 else 1)
            a = r * (0.73 if j % 2 else 1.0)
            pts.append(f"{x + a * cos(t):.5f} {y + a * sin(t):.5f} " + ("l" if j else "m"))
        return " ".join(pts) + " h"

    def loop(i, x, y, r):
        return (
            f"{x + r:.5f} {y:.5f} m {x + r:.5f} {y + r:.5f} {x - r:.5f} {y + r:.5f} "
            f"{x - r:.5f} {y:.5f} c {x - r:.5f} {y - r:.5f} {x + r:.5f} {y - r:.5f} "
            f"{x + r:.5f} {y:.5f} c h"
        )

    def layer(i, total, kind):
        r = 235 - 182 * i / total
        x = 256 + 11 * sin(0.03 * i)
        y = 256 + 14 * cos(0.06 * i)
        if kind == "drift":
            x += i * 650 / total
        if kind == "curves" and i % 3 == 1:
            shape = f"{x - r:.5f} {y - r * 0.8:.5f} {r * 2:.5f} {r * 1.6:.5f} re"
        elif kind == "curves":
            shape = loop(i, x, y, r)
        else:
            shape = polygon(i, x, y, r, 84 if kind == "long" else 10)
        ink = f"{0.5 + 0.45 * cos(i * 0.04):.5f} {0.5 + 0.45 * sin(i * 0.09):.5f} .25 rg"
        mode = kind == "multiply" and i % 19 == 7
        front = "/M gs " if mode else ""
        back = " /N gs" if mode else ""
        rule = "W" if i % 2 else "W*"
        extras = ""
        if kind == "marks" and i % 31 == 9:
            extras = (
                " 1 1 0 rg 118 155 280 245 re f 0 .25 .75 rg 30 242 460 55 re f "
                "BT /F 112 Tf 90 166 Td 0 0 0 rg (abc) Tj ET"
            )
        return f"{shape} {rule} n {front}{ink} -2 -2 516 516 re f{back}{extras}\n"

    def stack(kind, n):
        return "".join(layer(i, n, kind) for i in range(n))

    for variant in ("long", "curves", "drift", "forms", "letters", "marks", "multiply", "restore"):
        extra = ()
        bank = resources
        if variant == "restore":
            count = min(8, depth // 2)
            code = "".join(
                f"q 1 0 0 1 {j * 5 - 15} {j * 2 - 7} cm\n" + stack(variant, depth // count) + "Q\n"
                for j in range(count)
            )
        else:
            code = stack(variant, depth)
        if variant == "forms":
            extra = (
                stream(
                    "15 20 486 456 re W n\n" + code,
                    "/Type /XObject /Subtype /Form /BBox [0 0 512 512] /Resources << >>",
                ),
            )
            bank += " /XObject << /F1 4 0 R >>"
            code = "q 23 19 476 470 re W* n /F1 Do Q"
        elif variant == "letters":
            code = "BT /F 280 Tf 42 160 Td 7 Tr (AB) Tj ET\n" + code
        yield variant, document(code, extra, bank, size=(512, 512))


def ordinary(count):
    """Independent graphics states with small local clips, in page coordinates."""
    from pdfwriter import stream

    font = "/Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >>"
    image = stream(
        bytes((i * 73 + 17) % 256 for i in range(8 * 8 * 3)),
        "/Type /XObject /Subtype /Image /Width 8 /Height 8 /ColorSpace /DeviceRGB /BitsPerComponent 8",
    )
    fields = "/Type /XObject /Subtype /Form /BBox [1 2 14 14] /Resources "
    form = stream("1 1 m 14 0 l 11 14 l 2 13 l h W n 0 0 18 18 re f", fields + "<< >>")
    nested = stream("2 2 9 10 re W* n 1 0 0 1 1 -1 cm /A Do", fields + "<< /XObject << /A 5 0 R >> >>")
    resources = font + " /XObject << /I 4 0 R /A 5 0 R /B 6 0 R >>"
    box = "1 1 13 12 re W n "
    edges = "1 1 m 14 1 l 14 13 l 1 13 l h W* n "
    text = "BT /F 8 Tf 0 4 Td (Page) Tj ET"
    cover = "-5 -5 26 26 re f"
    # W uses fill coverage even when the path is stroked by S.
    dashed = "[2 1] .25 d .4 w 1 1 m 14 4 l 12 13 l 1 12 l h W S "
    bars = " ".join(f"{j} 2 1 10 re" for j in range(1, 14, 2))
    for label, local in (
        ("word", box + text),
        ("lines", edges + text),
        ("picture", box + "16 0 0 16 0 0 cm /I Do"),
        ("turned", ".9 .25 -.25 .9 3 -1 cm /A Do"),
        ("forms", box + "/B Do"),
        ("text", "BT /F 10 Tf 7 Tr 0 4 Td (AB) Tj ET " + cover),
        ("dashes", dashed + ".85 .2 .1 rg " + cover),
        ("evenodd", "1 1 13 12 re 3 3 9 7 re W* n " + cover),
        ("outline", bars + " W n 0 0 m 16 2 l 13 15 l 2 14 l h f"),
        ("huge", "-100000 -100000 m 14 -100000 l 12 13 l -100000 14 l h W n " + cover),
    ):
        code = "".join(
            f"q 1 0 0 1 {16 * (i % 62)} {16 * (i // 62 % 62)} cm .{i % 9} .3 .55 rg {local} Q\n" for i in range(count)
        )
        yield label, document(code, (image, form, nested), resources, size=(1000, 1000))


def phrases(count):
    """The same clipping cell can contain different words at different phases."""
    from random import Random

    rand = Random(765)
    resources = "/Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >>"
    words = ["".join(rand.choice("abcdfijlorsty") for _ in range(rand.randrange(3, 8))) for _ in range(count)]
    for name in ("varying", "tint", "translated", "numbers", "outer", "textclip"):
        code = []
        for i in range(count):
            x, y = 16 * (i % 62), 16 * (i // 62 % 62)
            w = words[i] if name != "numbers" else str(i)
            ink = f"{rand.random():.4f} .25 .34 rg" if name == "tint" else "0 g"
            move = f"1 0 0 1 {x} {y} cm"
            if name == "textclip":
                op = f"{move} BT /F 6 Tf 7 Tr 0 4 Td ({w}) Tj ET 0 0 14 14 re f"
            elif name == "translated":
                op = f"{x + 1} {y + 1} 13 12 re W n BT /F 6 Tf {x} {y + 4} Td ({w}) Tj ET"
            elif name == "outer":
                op = f"{move} 0 0 16 16 re W n BT /F 4 Tf 0 4 Td ({w}) Tj ET"
            else:
                op = f"{move} 1 1 13 12 re W n BT /F 6 Tf 0 4 Td ({w}) Tj ET"
            code.append(f"q {ink} {op} Q\n")
        yield name, document("".join(code), resources=resources, size=(1000, 1000))


def varied_clips():
    # Keep the ink fixed so neighboring groups collide in the copy
    # table. Translation alone cannot account for changes in the clip,
    # dash phase, backdrop, or interior shape.
    from random import Random

    rand = Random(8267)
    marks, words = [], []
    for i in range(5000):
        x, y = i % 80 * 8, i // 80 * 8
        marks.append(f"{rand.random():.4f} g {x} {y} 7 6 re f\n")
        dx = (i % 7) * 0.03
        words.append(
            f"q 1 0 0 1 {x} {y} cm 1 1 m 7 1 l {7 - dx:.2f} 7 l 1 7 l h W n "
            f".2 .4 .8 RG [1 1] {i % 3 * 0.25} d .6 w 0 1 m 6 {6 - dx:.2f} l S Q\n"
        )
    first = "".join(marks)
    yield "variations", document("".join(words), size=(640, 512))
    yield "backdrops", document(first + "".join(words), size=(640, 512))
    # A later blend which needs the whole destination must be able to
    # restart the page even if paints have already been submitted.
    later = "q /M gs .8 .3 .2 rg 5 5 475 324 re f Q"
    yield "late blend", document(first + later, resources="/ExtGState << /M << /BM /Multiply >> >>", size=(640, 512))


def compounds():
    from random import Random

    rand = Random(7589)
    code = ["q 1 3 93 89 re W* n\n"]
    for i in range(1400):
        x, y = rand.randrange(92), rand.randrange(92)
        cmds = [f"{rand.random():.5f} .25 .3 rg\n"]
        for j in range(2 + i % 8):
            a, b = x + rand.random(), y + rand.random()
            c, d = a + rand.random() * 2, b + rand.random() * 2
            if (i + j) % 3 == 2:
                a, c = c, a
            if j % 2:
                cmds.append(f"{a:.5f} {b:.5f} m {a:.5f} {d:.5f} l {c:.5f} {d:.5f} l {c:.5f} {b:.5f} l h\n")
            else:
                cmds.append(f"{a:.5f} {b:.5f} {c - a:.5f} {d - b:.5f} re\n")
        code.append("".join(cmds) + ("f*\n" if i % 2 else "f\n"))
    return "".join(code) + "Q\n"


def check_ordinary(work, binary, count, reference=None):
    for name, pdf in ordinary(count):
        picture = render(work, binary, pdf, 1000, timeout=90)
        assert picture and picture[:2] == (1000, 1000) and min(picture[2]) < 180, name
        if reference:
            other = render(work, reference, pdf, 1000, timeout=90)
            assert other and picture == other, name
        print(name, count, "clips passed", flush=True)
    for name, pdf in phrases(min(count, 62 * 62)):
        picture = render(work, binary, pdf, 1000, timeout=90)
        assert picture and min(picture[2]) < 180, name
        if reference:
            if name == "textclip":
                # Touch the same edges with a short list. For a large
                # list the reference can abandon its geometric sweep
                # and switch to the coarser tolerance of ordinary fills.
                rows = min(count // 62, 5)
                sample = dict(phrases(62 * rows))[name] if rows else pdf
                other = render(work, reference, sample, 1000, timeout=90)
                n = 3 * 1000 * 16 * rows
                assert other and picture[2][-n:] == other[2][-n:], name
            else:
                other = render(work, reference, pdf, 1000, timeout=90)
                assert other, name
                # An isolated partly clipped final curve can be drawn
                # by the reference's finer sweep instead of its batch.
                assert sum(abs(a - b) for a, b in zip(picture[2], other[2])) < 0.001 * len(picture[2]), name
        print(name, "passed", flush=True)
    for name, pdf in varied_clips():
        picture = render(work, binary, pdf, 640, timeout=90)
        assert picture and min(picture[2]) < 180, name
        if reference:
            other = render(work, reference, pdf, 640, timeout=90)
            assert other and picture == other, name
        print(name, "passed", flush=True)


def framed_paints():
    """A frame clips a complete painting. Compare it to the same painting
    without a frame and an independently rendered coverage image."""
    from random import Random

    rand = Random(621)
    font = "/Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >>"
    resources = font + " /ExtGState << /A << /ca .47 /CA .52 >> >>"
    oval = "5.25 36 m 5.25 78 66.75 78 66.75 36 c 66.75 -6 5.25 -6 5.25 36 c h "
    ring = oval + "23.5 24.5 25 23 re W* n "
    nested = oval + "W n 3 19 m 52 4 l 63 58 l 10 69 l h W n "
    backdrop = ".25 .51 .7 rg 0 0 360 96 re f .88 .74 .2 rg 0 32 360 25 re f "
    for label, windows in (
        ("ring", [ring]),
        ("nested", [nested]),
        ("frames", [oval + "W n ", ring, nested, oval + "W* n ", ring]),
    ):
        page = [backdrop, backdrop, "0 g 0 0 360 96 re f "]
        for j, clip in enumerate(windows):
            start = f"q 1 0 0 1 {72 * j} 12 cm "
            marks = ["/A gs "] if label != "frames" else []
            for i in range(168):
                x, y = rand.randrange(54), rand.randrange(54)
                ink = f"{rand.random():.4f} .18 {rand.random():.4f} rg "
                if label == "nested" and i % 3 == 0:
                    marks.append(ink + f"BT /F 6 Tf {x} {y + 3} Td (Map) Tj ET\n")
                else:
                    marks.append(
                        f"q {ink}1 0 0 1 {x} {y} cm 1 1 m 4 14 9 2 14 16 c "
                        "14 9 8 13 1 1 c h " + ("f" if i % 4 else ".4 w S") + " Q\n"
                    )
            marks = "".join(marks)
            page[0] += start + clip + marks + "Q\n"
            page[1] += start + marks + "Q\n"
            page[2] += start + clip + "1 g 0 0 72 72 re f Q\n"
        yield label, [document(c, resources=resources, size=(360, 96)) for c in page + [backdrop]]


def check_beside(work, binary):
    """An invisible polygon must not pick up the edges of the following frame."""
    def picture(extra):
        parts = []
        for i in range(12):
            x, y = 20 + 13 * i, 30 + 11 * i
            parts.append(f"q {x} {y} 5 5 re W n .8 0 0 rg {x} {y} m {x + 4} {y + 1} l {x + 2} {y + 5} l f ")
            if extra:
                parts.append(f"0 .7 0 rg {x + 20} {y} m {x + 24} {y + 1} l {x + 22} {y + 5} l f ")
            parts.append("Q ")
        parts.append("0 0 1 rg 2 2 m 198 2 l 198 198 l 2 198 l h 4 4 m 196 4 l 196 196 l 4 196 l h f*")
        image = render(work, binary, document("".join(parts), size=(200, 200)), 400)
        assert image and min(image[2]) == 0
        return image[2]

    error = max(abs(a - b) for a, b in zip(picture(True), picture(False)))
    assert error <= 2, ("polygon beside the clip", error)


def check_frames(work, binary):
    check_beside(work, binary)
    for name, pages in framed_paints():
        pictures = [render(work, binary, p, 360) for p in pages]
        assert all(pictures), name
        actual, full, mask, backdrop = [p[2] for p in pictures]
        assert any(0 < a < 255 for a in mask) and actual != full and actual != backdrop, name
        # The frame modulates the already composed colour exactly once,
        # including the background seen through translucent marks.
        error = [abs(c - (v * a + b * (255 - a) + 127) // 255) for c, v, a, b in zip(actual, full, mask, backdrop)]
        assert max(error) <= 1, (name, max(error), sum(error) / len(error))
        print(name, "frame coverage passed", flush=True)


def mixed_paints(depth):
    """Expand a partial push by repainting the parent before its details.
    Replace temporarily pushed shapes by flat fills with the same support."""
    for variant in ("partial", "restore", "drift"):
        a, b = [], []
        base, marks = "1 g 0 0 256 256 re f", []
        for i in range(depth):
            r = 118 - 94 * i / depth
            x = 128 + ((i % 5) - 2) / 4 + (154 * i / depth if variant == "drift" else 0)
            clip = (
                f"{x + r:.4f} 128 m {x + r:.4f} {128 + r:.4f} {x - r:.4f} {128 + r:.4f} "
                f"{x - r:.4f} 128 c {x - r:.4f} {128 - r:.4f} {x + r:.4f} {128 - r:.4f} "
                f"{x + r:.4f} 128 c W n "
            )
            color = f".{i % 9} .34 .{(i * 5) % 9} rg "
            if variant == "restore" and i % 7 == 3:
                # The smaller box is inside the first clip. Both partly
                # overlap the edge left visible by the following layer.
                one = "0 0 128.5 256 re"
                two = "40 20 84 220 re"
                a.append(f"q {one} W n 0 g 0 0 256 256 re f {two} W* n 1 g 0 0 256 256 re f Q")
                b.append(f"0 g {one} f 1 g {two} f*")
            if variant != "restore" and (i % 6 in (2, 3) or i in (0, depth - 1)):
                shape = "0 0 130.4 256 re f" if i == 0 or i % 2 else "12 30 m 180 128 90 170 205 240 c 0 250 l h f*"
                paint = color + shape
                marks.append(paint)
            else:
                paint = base = color + "0 0 256 256 re f"
                marks = []
            a.append(clip + paint)
            b.append(clip + " ".join([base] + marks))
        yield variant, [document("\n".join(rows), size=(256, 256)) for rows in (a, b)]


def framed_stack(work, binary):
    # A compound frame with a window on earlier marks. The child
    # clips cross both the window and the overprint on top.
    from pdfwriter import stream

    bank = "/ExtGState << /H << /ca .5 >> >>"
    under = "0 .7 0 rg 0 0 128 128 re f q 30 5 m 90 8 l 68 123 l h W n 1 0 0 rg 0 0 128 128 re f Q "
    frame = "q 0 0 128 128 re 42 13 24 99 re W* n 1 g 0 0 128 128 re f "
    over = "Q q 0 0 1 rg 62 26 54 16 re f Q"
    marks = []
    for i in range(240):
        r = 62 - i / 5
        marks.append(f"{64 - r} 64 m 64 {64 + r} l {64 + r} 64 l 64 {64 - r} l h W n 0 {i % 2} 1 rg 0 0 128 128 re f")
        if i % 17 == 6:
            marks.append("q /H gs 1 0 0 rg 8 8 89 114 re f Q")
    code = "\n".join(marks) + " "

    def draw(body, extra=(), resources=bank):
        image = render(work, binary, document(body, extra, resources, size=(128, 128)), 128)
        assert image
        return image[2]

    base = draw(under)
    inner = draw("q " + code + over)
    outer = draw(under + frame + code + over)
    for i in range(128 * 128):
        x, y = i % 128, 127 - i // 128
        src = base if 42 <= x < 66 and 13 <= y < 112 and not (x >= 62 and 26 <= y < 42) else inner
        assert outer[3 * i : 3 * i + 3] == src[3 * i : 3 * i + 3], (x, y)
    form = stream(code, "/Type /XObject /Subtype /Form /BBox [0 0 128 128] /Resources << " + bank + " >>")
    wrapped = draw(under + frame + "/F Do " + over, (form,), "/XObject << /F 4 0 R >>")
    assert wrapped == outer


def check_mixed(work, binary):
    framed_stack(work, binary)
    for depth in (26, 512):
        for name, pages in mixed_paints(depth):
            a, b = [render(work, binary, p, 256, timeout=90) for p in pages]
            assert a and b and min(a[2]) < 180 and max(abs(x - y) for x, y in zip(a[2], b[2])) <= 1, name
            print(name, depth, "mixed layers passed", flush=True)


def box_program():
    # Saved CTMs, non-integral and reversed extents, both rectangle
    # spellings and both fill rules. The width setting changes no fills.
    # An empty text object makes the full interpreter handle the same operations.
    from random import Random

    rand = Random(7839)
    code = ["q 2 3 91 89 re W n\n"]
    for i in range(6000):
        x, y = rand.random() * 94, rand.random() * 94
        w, h = rand.random() * 12, rand.random() * 10
        x1, y1 = x + w, y + h
        clip = (
            f"{x1:.5f} {y:.5f} {-w:.5f} {h:.5f} re W* n"
            if i % 2
            else f"{x:.5f} {y:.5f} m {x1:.5f} {y:.5f} l {x1:.5f} {y1:.5f} l {x:.5f} {y1:.5f} l h W n"
        )
        color = f"{rand.random():.5f} g" if i % 3 else f"{rand.random():.5f} {rand.random():.5f} {rand.random():.5f} rg"
        matrix = "0 1 -1 0 96 0 cm " if i % 11 == 4 else ""
        code.append(f"q {matrix}{clip} {color} 0 0 96 96 re f* 0 g {x:.5f} {y:.5f} 1 1 re f Q\n")
    return "".join(code) + "Q\n"


def check_masks(work, binary):
    # Compare overlapping strips to the same paints with split edges.
    # Check rotations, opposite traversal and both projection axes.
    def compare(a, b):
        imgs = [render(work, binary, document(code, size=(96, 96)), 192) for code in (a, b)]
        assert all(imgs)
        assert max(abs(x - y) for x, y in zip(imgs[0][2], imgs[1][2])) <= 1

    mask = "3 12 m 103 -1 87 70 70 94 c 6 77 l h 40 30 12 33 re W* n .98 .2 -.2 .98 12 -7 cm\n"
    for vertical in (False, True):
        for reverse in (False, True):
            rects, polygons = [], []
            for i in range(32):
                x = (31 - i if reverse else i) * 3
                a, b, w, h = (x, -10, 5, 120) if vertical else (-10, x, 120, 5)
                ink = f"{i / 32:.4f} .25 .6 rg "
                rects.append(ink + f"{a} {b} {w} {h} re f\n")
                polygons.append(
                    ink + f"{a} {b} m {a + w / 2} {b} l {a + w} {b} l {a + w} {b + h} l {a} {b + h} l h f\n"
                )
            compare(mask + "".join(rects), mask + "".join(polygons))

    # Repeating this opaque sequence has no effect, also where an
    # interior cutout intersects another component or winds backwards.
    holes = "".join(f"{x} {y} 5 5 re {x + 4} {y + 1} -3 3 re " for x in range(0, 96, 6) for y in range(0, 96, 6))
    paints = "1 0 0 rg 0 0 m 100 0 l 85 105 l 0 50 l f 0 0 1 rg 0 50 m 90 14 l 55 95 l h f\n"
    for rule in ("W", "W*"):
        prefix = holes + "4 20 85 3 re " + rule + " n "
        compare(prefix + paints, prefix + paints * 256)
        # Both vertical sides miss the remaining strip. The horizontal
        # edge between them still cuts through a fractional row.
        back = prefix + "0 0 96 96 re W n 1 0 0 rg 0 0 96 96 re f "
        crop = "-1 16.25 98 57.125 re W* n 0 0 1 rg -1 -1 98 98 re f "
        compare(back + crop, back + crop * 64)
    boxes = box_program()
    compare(boxes, "0 w " + boxes)
    compare(boxes, "BT ET " + boxes)
    # A late non-rectangle makes speculative parsing fall back.
    triangle = "0 0 1 rg 0 0 m 30 55 l 80 20 l h f"
    compare(boxes + triangle, "0 w " + boxes + triangle)
    groups = compounds()
    compare(groups, "BT ET " + groups)
    for tail in (triangle, "0 g " + "3 3 4 4 re " * 40 + "f*"):
        compare(groups + tail, "BT ET " + groups + tail)
    print("clip and paint equivalences passed", flush=True)


def check_stacks(work, binary, depth, reference=None):
    from resource import getrusage, RUSAGE_CHILDREN

    def cpu():
        usage = getrusage(RUSAGE_CHILDREN)
        return usage.ru_utime + usage.ru_stime

    check_masks(work, binary)
    if reference:
        for name, pdf in stacks(min(24, depth)):
            a = render(work, reference, pdf, 512)
            b = render(work, binary, pdf, 512)
            assert a and b and max(abs(x - y) for x, y in zip(a[2], b[2])) <= 1, name
        print("small stacks agree with reference", flush=True)
    for name, pdf in stacks(depth):
        start = cpu()
        picture = render(work, binary, pdf, 512, timeout=90)
        elapsed = cpu() - start
        assert picture and picture[:2] == (512, 512), name
        rgb = picture[2]
        assert any(c < 240 for c in rgb), name
        assert rgb[:3] == b"\xff\xff\xff", name
        if reference:
            baseline = render(work, reference, pdf, 512, timeout=90)
            assert baseline and max(abs(x - y) for x, y in zip(rgb, baseline[2])) <= 1, name
        print(f"{name:10}  {depth:6} layers   {elapsed:.4f} CPU s", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        if sys.argv[2:3] == ["--mixed"]:
            check_mixed(work, sys.argv[1])
        elif sys.argv[2:3] == ["--frames"]:
            check_frames(work, sys.argv[1])
        elif sys.argv[2:3] == ["--ordinary"]:
            n = int(sys.argv[3]) if len(sys.argv) > 3 else 62 * 62
            check_ordinary(work, sys.argv[1], n, sys.argv[4] if len(sys.argv) > 4 else None)
        elif sys.argv[2:3] == ["--chains"]:
            depth = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
            if depth < 4:
                raise ValueError("use at least four layers")
            check_stacks(work, sys.argv[1], depth, sys.argv[4] if len(sys.argv) > 4 else None)
        else:
            check(work, sys.argv[1])
