# SPDX-License-Identifier: AGPL-3.0-or-later
"""Long stacks of clips, one within the other with a mark in each, below still other clips.
Those let through a share of the finished stack at each pixel, whatever they are; its colours
change slowly, so that it does not matter where in a pixel the share lies. A clip around all
that can be seen changes nothing, but one that ends in the outermost pixels shades them.
Text in a stack keeps a clip of its own. Rectangles are cut as exactly as other outlines, also
where two of them reach the same pixels.
"""

from math import cos, pi, sin
from subprocess import TimeoutExpired
import sys
import tempfile
from pdfwriter import document, render, stream

SIDE = 200
PAGE = f"0 0 {SIDE} {SIDE} re"
SKY = f"0 0 1 rg {PAGE} f "
FACE = "/Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> /XObject << /I 4 0 R >>"
IMAGE = "/Type /XObject /Subtype /Image /Width 4 /Height 4 /BitsPerComponent 8 /ColorSpace /DeviceRGB"
FORM = f"/Type /XObject /Subtype /Form /BBox [0 0 {SIDE} {SIDE}]"


def outline(n, x, y, r, turn=0.0, tips=1.0):
    points = [(r * (tips if i & 1 else 1), turn + 2 * pi * i / n) for i in range(n)]
    return " ".join(
        f"{x + s * cos(a):.3f} {y + s * sin(a):.3f} {'l' if i else 'm'}" for i, (s, a) in enumerate(points)
    ) + " h "


def circle(x, y, r):
    k = 0.5523 * r
    return (
        f"{x + r} {y} m {x + r} {y + k} {x + k} {y + r} {x} {y + r} c {x - k} {y + r} {x - r} {y + k} {x - r} {y} c "
        f"{x - r} {y - k} {x - k} {y - r} {x} {y - r} c {x + k} {y - r} {x + r} {y - k} {x + r} {y} c h "
    )


def stack(levels, corners=9):
    out = []
    for i in range(levels):
        shape = outline(corners, 100 + 5 * sin(0.01 * i), 100, 130 * (1 - i / levels), 0.02 * i, 1.1 if i % 3 else 1)
        color = " ".join(f"{0.5 + 0.5 * cos(3 * i / levels + 2 * c):.3f}" for c in range(3))
        out.append(f"{shape}W n {color} rg {PAGE} f")
    return "\n".join(out)


HOLE = outline(10, 100, 100, 60, 0.3, 1.6) + circle(130, 90, 12)
CUTS = {
    "a circle": circle(90, 110, 75) + "W n ",
    "a star with a hole": HOLE + "W* n ",
    "two outlines": circle(90, 110, 75) + "W n " + HOLE + "W* n ",
}
AROUND = {
    "an octagon": outline(8, 100, 100, 160, 0.1) + "W n ",
    "a circle around everything": circle(100, 100, 150) + "W n ",
    "a turned box": outline(4, 100, 100, 300, 0.2) + "W* n ",
}


def picture(work, binary, code, extra=(), resources="", side=SIDE, timeout=30):
    out = render(work, binary, document(code, extra, resources, (SIDE, SIDE)), side, timeout)
    assert out, "refused"
    return out[2]


def in_form(work, binary, code):
    return picture(work, binary, SKY + "/X Do", (stream(code, FORM),), "/XObject << /X 4 0 R >>")


def same(found, want, most):
    far = max(abs(a - b) for a, b in zip(found, want))
    assert far <= most, f"{far} levels off"


def cut(work, binary, clip, code):
    plain = picture(work, binary, SKY + code)
    share = picture(work, binary, f"0 g {PAGE} f {clip} 1 g {PAGE} f")
    sky = bytes((0, 0, 255)) * (SIDE * SIDE)
    want = [(b * (255 - s) + p * s) / 255 for p, s, b in zip(plain, share, sky)]
    same(picture(work, binary, SKY + clip + code), want, 4)
    same(in_form(work, binary, clip + code), want, 4)


def painted(work, binary):
    # A single painted edge must cut the finished stack, however deep.
    shape = circle(90, 110, 75)
    code = stack(1500)
    plain = picture(work, binary, f"1 g {PAGE} f " + code)
    share = picture(work, binary, f"0 g {PAGE} f 1 g {shape}f")
    sky = bytes((0, 0, 255)) * (SIDE * SIDE)
    want = [(b * (255 - s) + p * s) / 255 for p, s, b in zip(plain, share, sky)]
    for finish in ("W f", "W* f*"):
        same(picture(work, binary, f"{SKY}1 g {shape}{finish} " + code), want, 4)


def repaints(work, binary):
    # The last solid fill hides all the others, right up to the edge of its clip.
    paths = [outline(7, 100, 100, 80 - i / 4, .007 * i) + "W n " for i in range(160)]
    red = "".join(p + f"1 0 0 rg {PAGE} f " for p in paths[:80])
    blue = f"0 0 1 rg {PAGE} f "
    first = red + paths[80]
    last = blue + "".join(p + blue for p in paths[81:])
    plain = picture(work, binary, first + last)
    for n in (256, 8192):
        extra = f"0 1 0 rg {PAGE} f " * n
        same(picture(work, binary, first + extra + last), plain, 0)


def surrounded(work, binary, clip, code):
    plain = picture(work, binary, SKY + code)
    same(picture(work, binary, SKY + clip + code), plain, 1)
    same(in_form(work, binary, clip + code), plain, 1)


def touched(work, binary):
    """Upright sides at 10.3 and 50.6, like the box of a form, but not a rectangle."""
    clip = "10.3 10.3 m 50.6 10.3 l 50.6 50.6 l 30 90 l 10.3 50.6 l h W n "
    form = stream(f"{clip} 1 0 0 rg {PAGE} f", "/Type /XObject /Subtype /Form /BBox [10.3 10.3 50.6 50.6]")
    out = picture(work, binary, "/X Do", (form,), "/XObject << /X 4 0 R >>")
    row = out[3 * SIDE * (SIDE - 30) :]
    for x, share in ((9, 0), (10, 0.7), (11, 1), (49, 1), (50, 0.6), (51, 0)):
        assert abs(row[3 * x + 1] - 255 * (1 - share)) <= 2, f"column {x}: {row[3 * x + 1]}"


def text(work, binary):
    """The turned picture makes a layer of all that lies in the circle."""
    code = (
        f"1 1 1 rg {PAGE} f 0 g q {outline(4, 100, 100, 40)} W n BT /F 60 Tf 10 80 Td (WWWW) Tj ET Q "
        "q 40 10 -10 40 80 20 cm /I Do Q "
    )
    image = stream(bytes(range(0, 240, 5)), IMAGE)
    plain = picture(work, binary, code, (image,), FACE)
    found = picture(work, binary, circle(100, 100, 99) + "W n " + code, (image,), FACE)
    for y in range(40, 160):
        row = slice(3 * (y * SIDE + 40), 3 * (y * SIDE + 160))
        same(found[row], plain[row], 2)


def pictures(work, binary):
    """Circles that cross each other all around, with a picture in each. All see the last one but for their edge."""
    colors = [bytes((40 * i, 255 - 40 * i, 90)) * 16 for i in range(5)]
    names = " ".join(f"/I{i} {4 + i} 0 R" for i in range(5))
    code = "".join(
        f"{circle(100 + 0.6 * cos(i / 4), 100 + 0.6 * sin(i / 4), 96)}W n q {SIDE} 0 0 {SIDE} 0 0 cm /I{i % 5} Do Q "
        for i in range(100)
    )
    found = picture(work, binary, code, [stream(c, IMAGE) for c in colors], f"/XObject << {names} >>", 1000, 10)
    row = found[3 * 500 * 1000 : 3 * 501 * 1000]
    assert row[:48] == row[-48:] == b"\xff" * 48, "outside"
    assert row[3 * 24 : 3 * 976] == colors[4][:3] * 952, "inside"


def upright(work, binary):
    """A colour keeps of each pixel what lies in its box, but not in the next one."""
    def part(low, high, at):
        return max(0, min(high, at + 1) - max(low, at))

    code, steps, before = [], [], (1, 1, 1)
    for i in range(300):
        x, y = 5 + 0.05 * i + 0.4 * sin(0.3 * i), 5 + 0.045 * i + 0.4 * cos(0.2 * i)
        color = i % 7 / 6, i % 100 / 99, i / 300
        code.append(f"{x:.3f} {y:.3f} {SIDE - 2 * x:.3f} {SIDE - 2 * y:.3f} re W n {'%.3f %.3f %.3f' % color} rg {PAGE} f")
        steps.append([255 * (c - old) for c, old in zip(color, before)])
        before = color
        if i:
            x, y = max(x, inner[0]), max(y, inner[1])
        inner = x, y
        steps[-1] += inner
    found = picture(work, binary, "\n".join(code))
    for at in range(2, SIDE, 11):
        rows = [(r, g, b, x, part(y, SIDE - y, at)) for r, g, b, x, y in steps]
        line = []
        for column in range(SIDE):
            parts = [high * part(x, SIDE - x, column) for *_, x, high in rows]
            line += [255 + sum(step[c] * p for step, p in zip(steps, parts)) for c in range(3)]
        same(found[3 * SIDE * at : 3 * SIDE * (at + 1)], line, 2)


def filled_by_forms(work, binary, often):
    """Every so often the same form fills the layer, in the colour that is set."""
    code = stack(8000, 100)
    parts = code.split(f"{PAGE} f")
    mixed = "".join(p + (f"{PAGE} f" if i % often else "/X Do") for i, p in enumerate(parts[:-1]))
    found = picture(work, binary, mixed, (stream(f"{PAGE} f", FORM),), "/XObject << /X 4 0 R >>", timeout=20)
    same(found, picture(work, binary, code), 1)


def filled_in_pieces(work, binary, area):
    """The same rectangle, drawn with more points than it has corners."""
    code = stack(4000, 30)
    found = picture(work, binary, code.replace(PAGE, area), side=1000, timeout=10)
    same(found, picture(work, binary, code, side=1000), 1)


def many(work, binary):
    levels = 100000
    code = "\n".join(f"{circle(90, 110, round(75 - 0.0007 * i, 4))}W n 0 .{i % 10} 1 rg {PAGE} f" for i in range(levels))
    # A lens reaches back to the middle of the last circle. Another
    # cut leaves no common point. It cannot change the earlier colours.
    lens = "96 100 m 106 100 106 120 96 120 c 88 120 88 100 96 100 c h W n "
    page = SKY + CUTS["two outlines"] + code + f" {lens}1 0 0 rg {PAGE} f"
    page += " " + circle(84, 110, 3.8) + f"W n 0 1 0 rg {PAGE} f"
    pixels = picture(work, binary, page, side=1000, timeout=20)
    middle = 3 * (450 * 1000 + 450)
    assert pixels[middle - 15] == 0 and pixels[middle - 13] == 255, "left of the lens"
    assert pixels[middle + 15 : middle + 18] == bytes((255, 0, 0)), "inside the lens"


PIECES = {
    "sides in halves": "-9 -9 m 90 -9 l 210 -9 l 210 90 l 210 210 l 90 210 l -9 210 l -9 90 l h",
    "a side that is a curve": "-9 -9 m 50 -9 120 -9 210 -9 c 210 210 l -9 210 l h",
    "a beginning on a side": "90 -9 m 210 -9 l 210 210 l -9 210 l -9 -9 l h",
}

with tempfile.TemporaryDirectory() as work:
    cases = [(f"{n} levels in {name}", cut, clip, stack(n)) for n in (100, 1500) for name, clip in CUTS.items()]
    cases += [(f"1500 levels in {name}", surrounded, clip, stack(1500)) for name, clip in AROUND.items()]
    cases += [("a painted clip", painted), ("a side in the last pixels of a form", touched)]
    cases.append(("a repainted clip", repaints))
    cases += [("text with its own clip", text), ("a picture in each", pictures)]
    cases += [("upright boxes", upright), ("100000 levels", many)]
    cases += [(f"a form in every level of {n}", filled_by_forms, n) for n in (1, 7)]
    cases += [(f"a rectangle with {name}", filled_in_pieces, area) for name, area in PIECES.items()]
    wrong = []
    for name, test, *rest in cases:
        try:
            test(work, sys.argv[1], *rest)
        except (AssertionError, TimeoutExpired) as e:
            wrong.append(f"{name}: {e}")
    assert not wrong, "\n".join(wrong)
    print(f"{len(cases)} stacks of clips below others")
