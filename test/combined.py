#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Combined path operators must let the stroke see the original backdrop."""

from math import cos, pi, sin
from pathlib import Path
from pdfwriter import document, render, stream
import subprocess
import sys
import tempfile


PAPER = ".2 .6 .4 rg 0 0 48 48 re f "
INK = ".8 .2 .6 rg .4 .8 .2 RG "
FILL = (0.8, 0.2, 0.6)
PEN = (0.4, 0.8, 0.2)
BLEND = {
    "Normal": lambda b, s: s,
    "Multiply": lambda b, s: b * s,
    "Screen": lambda b, s: b + s - b * s,
    "Difference": lambda b, s: abs(b - s),
}


def color(mode, back_alpha, src, opacity):
    # Source-over on a possibly transparent backdrop, followed by paper.
    def component(b, s):
        base = 1 - back_alpha + back_alpha * b
        mark = (1 - back_alpha) * s + back_alpha * BLEND[mode](b, s)
        return round(255 * ((1 - opacity) * base + opacity * mark))

    return tuple(map(component, (0.2, 0.6, 0.4), src))


def check(work, binary):
    def draw(code, res, extra=()):
        result = render(work, binary, document(code, extra, res, size=(48, 48)), 48)
        assert result, (code, res)
        return result[2]

    def pixel(data, x, y, wanted):
        j = 3 * ((47 - y) * 48 + x)
        rgb = tuple(data[j : j + 3])
        assert max(abs(p - q) for p, q in zip(rgb, wanted)) <= 1, (x, y, rgb, wanted)

    def state(mode="Normal", alpha=0.25, back=1, mask=""):
        return f"/ExtGState << /G << /BM /{mode} /ca .5 /CA {alpha} {mask} >> /P << /ca {back} >> >>"

    # A stroke knocks out the underlying fill, unless it has no opacity at all.
    count = 0
    for mode in BLEND:
        for back in (0, 0.625, 1):
            for alpha in (0, 0.25, 1):
                prefix = "q /P gs " + PAPER + "Q " if back else ""
                data = draw(prefix + INK + "/G gs 8 w 12 12 24 24 re B", state(mode, alpha, back))
                paper = color(mode, back, PEN, 0)
                pen = color(mode, back, PEN, alpha)
                fill = color(mode, back, FILL, 0.5)
                for x in range(48):
                    for y in range(48):
                        d = max(abs(x - 23.5), abs(y - 23.5))
                        pixel(data, x, y, fill if d < (8 if alpha else 12) else pen if d < 16 else paper)
                        count += 1

    paper = color("Normal", 1, PEN, 0)
    fill = color("Normal", 1, FILL, 0.5)
    pen = color("Normal", 1, PEN, 0.25)
    for op in ("B", "B*", "b", "b*"):
        prefix = PAPER + INK + "/G gs 4 w "
        data = draw(prefix + "6 6 36 36 re 16 16 16 16 re " + op, state())
        pixel(data, 24, 24, paper if "*" in op else fill)
        pixel(data, 16, 24, pen)
        pixel(data, 11, 24, fill)
        # Fill always closes an open subpath. Only b and b* close its stroke.
        data = draw(prefix + "10 10 m 38 10 l 38 38 l 10 38 l " + op, state())
        pixel(data, 10, 24, pen if op[0] == "b" else fill)
        pixel(data, 9, 24, pen if op[0] == "b" else paper)
        pixel(data, 37, 24, pen)

    # A scale on the path must not alter an earlier clip or a soft mask.
    mask = stream(
        "1 g 0 0 24 48 re f",
        "/Type /XObject /Subtype /Form /BBox [0 0 48 48] "
        "/Resources << >> /Group << /S /Transparency /I true /CS /DeviceGray >>",
    )
    code = PAPER + INK + "12 0 36 48 re W n /G gs 2 0 0 2 0 0 cm 4 w 6 6 12 12 re B"
    data = draw(code, state(mask="/SMask << /S /Alpha /G 4 0 R >>"), [mask])
    for x, wanted in ((10, paper), (13, pen), (18, fill), (28, paper), (36, paper)):
        pixel(data, x, 24, wanted)

    # A pending clip takes effect only after both marks have been drawn.
    code = PAPER + "q " + INK + "/G gs 8 w 12 12 24 24 re W B 0 g 0 0 48 48 re f Q"
    data = draw(code, state())
    pixel(data, 9, 24, pen)
    pixel(data, 13, 24, tuple(round(p * 0.5) for p in pen))
    pixel(data, 23, 24, tuple(round(p * 0.5) for p in fill))

    # In a second knockout group the entire pair replaces a preceding
    # mark. The blend mode still sees the page under that outer group.
    form = stream(
        "1 0 0 rg 0 0 48 48 re f " + INK + "/G gs 8 w 12 12 24 24 re B",
        "/Type /XObject /Subtype /Form /BBox [0 0 48 48] "
        "/Group << /S /Transparency /I false /K true /CS /DeviceRGB >> "
        "/Resources << " + state("Multiply") + " >>",
    )
    data = draw(PAPER + "/F Do", "/XObject << /F 4 0 R >>", [form])
    pixel(data, 4, 24, (255, 0, 0))
    pixel(data, 13, 24, color("Multiply", 1, PEN, 0.25))
    pixel(data, 24, 24, color("Multiply", 1, FILL, 0.5))

    # Compare a clipped curved path to its explicit two-mark equivalent.
    # Both use a partially transparent backdrop and a nontrivial CTM.
    modes = (
        "Normal Multiply Screen Overlay Darken Lighten ColorDodge ColorBurn "
        "HardLight SoftLight Difference Exclusion Hue Saturation Color Luminosity"
    )
    for mode in modes.split():
        res = state(mode, back=0.625)
        prefix = "q /P gs " + PAPER + "Q "
        setup = INK + "/G gs 3.25 6 40 33.5 re W n 1 .12 -.18 .82 5 1 cm 3 w [5 2] 1 d "
        path = "10 9 m 17 45 29 5 40 35 c 38 9 l "
        actual = draw(prefix + setup + path + "b*", res)
        form = stream(
            setup + path + "f* " + path + "s",
            "/Type /XObject /Subtype /Form /BBox [0 0 48 48] "
            "/Group << /S /Transparency /I false /K true /CS /DeviceRGB >> "
            "/Resources << " + res + " >>",
        )
        explicit = draw(prefix + "/F Do", res + " /XObject << /F 4 0 R >>", [form])
        # Without a mode the pair is painted finer than any group.
        assert max(abs(p - q) for p, q in zip(actual, explicit)) <= (7 if mode == "Normal" else 1), mode

    # Force many different dependencies between neighboring windows,
    # including two overlapping marks consecutive in submission order.
    cells = [f"{1 + 8 * x} {1 + 8 * y} 6 6 re B " for y in range(6) for x in range(6)]
    code = PAPER + "/G gs 2 w 2 M " + INK + "".join(cells)
    code += "0 1 0 rg 1 0 0 RG " + "".join(reversed(cells))
    code += INK + "".join(cells[11:] + cells[:11])
    data = draw(code, state())
    for x in range(48):
        for y in range(48):
            interior = 2 <= x % 8 < 6 and 2 <= y % 8 < 6
            a = 0.5 if interior else 0.25
            first = FILL if interior else PEN
            middle = (0, 1, 0) if interior else (1, 0, 0)
            rgb = (51, 153, 102)
            for src in (first, middle, first):
                rgb = tuple(round(v * (1 - a) + 255 * c * a) for v, c in zip(rgb, src))
            pixel(data, x, y, rgb)
    print(count, "pixels, four operators, masks, 16 blend modes and 108 overlapping pairs passed")


def widths(work, binary):
    """A crowded outline as wide as the page, a pair in a narrow soft mask, and a pair as wide as the page:
    the painter keeps its rows from one paper to the next."""
    mask = stream(
        "1 g .5 G 7 w 17 17 40 45 re B",
        "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency /CS /DeviceGray >>",
    )
    turns = [2 * pi * 173 * i / 901 for i in range(901)]
    star = " l ".join(f"{100 + 99 * cos(t):.2f} {100 + 99 * sin(t):.2f}" for t in turns).replace("l", "m", 1)
    page = (
        f"0 1 0 rg {star} l f* q .9 .7 -.7 .9 90 22 cm /G gs 1 0 0 rg 5 5 80 80 re f Q "
        "0 0 1 rg 1 0 0 RG 3 w 3 3 m 197 9 l 30 197 l b "
    )
    state = "/ExtGState << /G << /SMask << /Type /Mask /S /Luminosity /G 4 0 R >> >> >>"
    path = Path(work) / "pages.pdf"
    path.write_bytes(document(page, [mask], state, (200, 200)))
    pictures = []
    for times in 1, 6:
        subprocess.run([Path(binary).resolve(), path, "300", Path(work) / "page", *["1"] * times], capture_output=True, check=True)
        pictures.append((Path(work) / "page_p1.ppm").read_bytes())
    assert len(set(pictures)) == 1 and len(set(pictures[0])) > 9
    print("Pairs on papers of several widths passed")


def ring(x, y, r):
    k = 0.5523 * r
    return (
        f"{x + r} {y} m {x + r} {y + k} {x + k} {y + r} {x} {y + r} c {x - k} {y + r} {x - r} {y + k} {x - r} {y} c "
        f"{x - r} {y - k} {x - k} {y - r} {x} {y - r} c {x + k} {y - r} {x + r} {y - k} {x + r} {y} c h "
    )


def star(x, y, r):
    points = (f"{x + r * sin(0.8 * pi * i):.3f} {y + r * cos(0.8 * pi * i):.3f}" for i in range(5))
    return " l ".join(points).replace("l", "m", 1) + " l h "


def frames():
    """Marks beside each other in several frames: the code of a page, a form that it draws, and how
    exact the picture is."""
    marks = []
    for i in range(25):
        x, y = 20.3 + 40 * (i % 5), 20.6 + 40 * (i // 5)
        shape = ring, star, lambda x, y, r: f"{x - r} {y - r} {1.9 * r} {1.7 * r} re "
        marks.append(("[5 3] 1 d " if i % 4 == 3 else "") + shape[i % 3](x, y, 13.2) + ("B* " if i % 2 else "B "))
    corners = [(40 * (i % 5), 40 * (i // 5)) for i in range(25)]
    plain = "".join(f"q {m}Q " for m in marks)
    text = "2 Tr BT /T 60 Tf 15 70 Td (Rag) Tj 0 60 Td (Oh) Tj ET "
    form = "/Type /XObject /Subtype /Form /BBox [0 0 200 200] /Resources << /ExtGState << /G 6 0 R >> >> "
    group = form + "/Group << /S /Transparency /I true >>"
    yield "alone", "/G gs " + plain, "", 1
    yield "in a box", "/G gs 7.3 9.4 170.2 171.9 re W n " + plain, "", 1
    yield "in a ring", ring(100, 100, 88) + "W n /G gs " + plain, "", 1
    boxes = (f"q {x + 4} {y + 7.7} 25.5 24.4 re W n {m}Q " for (x, y), m in zip(corners, marks))
    yield "each in a box", "/G gs " + "".join(boxes), "", 1
    rings = (f"q {ring(x + 9, y + 21, 19)}W n {m}Q " for (x, y), m in zip(corners, marks))
    yield "each in a ring", "/G gs " + "".join(rings), "", 16
    yield "in a form", "/G gs /F Do", stream(plain, form), 1
    yield "in a group", "/F Do", stream("/G gs " + plain, group), 1
    yield "letters", "/G gs " + text, "", 1
    yield "letters in a ring", ring(100, 100, 70) + "W n /G gs " + text, "", 1


def opacity(work, binary):
    """What two opaque pictures say about the shares of the fill and of the outline in a pixel
    holds for the two with an opacity as well."""
    fonts = "/Font << /T << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> >> "
    inks = ("0 g 1 G", 1, 1), ("1 g 0 G", 1, 1), (".8 .2 .6 rg .4 .8 .2 RG", 0.3, 0.6)
    count = 0
    for name, code, form, off in frames():
        found = []
        for colors, a, b in inks:
            state = f"<< /ca {a} /CA {b} >>"
            res = fonts + f"/ExtGState << /G {state} >> /XObject << /F 4 0 R >>"
            objects = [form or b"null", b"null", state.encode()]
            found.append(render(work, binary, document(f"{colors} 3 w {code}", objects, res, (200, 200)), 300)[2])
        for i, (fill, line, seen) in enumerate(zip(*found)):
            fill, line = 1 - fill / 255, 1 - line / 255
            wanted = 255 * (1 - a * fill * (1 - FILL[i % 3]) - b * line * (1 - PEN[i % 3]))
            assert abs(seen - wanted) <= off, (name, i // 3 % 300, i // 900, seen, wanted)
        count += 1
    print(count, "frames around pairs with an opacity passed")


def stamps(work, binary):
    """The box of a form cuts a fill with its outline each time that the form is drawn."""
    places = "", "1 0 0 1 95 4 cm ", "1 0 0 1 40 90 cm "
    for state in "<< /ca 1 /CA 1 >>", "<< /ca .4 /CA .7 >>", "<< /ca 1 /CA .5 >>":
        for shape in ring(50, 50, 40), star(50, 50, 60), "5 5 90 90 re ":
            for paint in "B", "b*":
                code = f"/G gs 1 0 0 rg 0 0 1 RG 9 w {shape}{paint} "
                box = "/Type /XObject /Subtype /Form /BBox [20 20 70 80] /Resources << /ExtGState << /G 5 0 R >> >>"
                res = "/ExtGState << /G 5 0 R >> /XObject << /F 4 0 R >>"
                pictures = []
                for mark in "/F Do", "20 20 50 60 re W n " + code:
                    page = "".join(f"q {at}{mark} Q " for at in places)
                    pdf = document(page, [stream(code, box), state], res, (200, 200))
                    pictures.append(render(work, binary, pdf, 200)[2])
                assert max(abs(x - y) for x, y in zip(*pictures)) <= 1, (state, shape, paint)
    print("Pairs cut by the box of a form that is drawn again passed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        check(work, sys.argv[1])
        widths(work, sys.argv[1])
        opacity(work, sys.argv[1])
        stamps(work, sys.argv[1])
