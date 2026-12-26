#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Combined path operators must let the stroke see the original backdrop."""

from pdfwriter import document, render, stream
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
        assert max(abs(p - q) for p, q in zip(actual, explicit)) <= 1, mode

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


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        check(work, sys.argv[1])
