# SPDX-License-Identifier: AGPL-3.0-or-later
"""Boxes that mix with the page, each within a circle of its own, look like the circles themselves, as do circles
that are cut by their own outline. Stars that come in turn at a few places have one edge at each. Lines with dashes
look alike in all clips, and pictures on their side like upright ones whose samples are turned. None of this may cost
much more than its plain form."""

from math import cos, pi, sin
from random import Random
from resource import RUSAGE_CHILDREN, getrusage
import sys
import tempfile
from pdfwriter import document, render, stream

SIDE, SAMPLES = 1000, 600
PAPER = f".9 .8 .7 rg 0 0 {SIDE} {SIDE} re f /M gs "


def circle(x, y, r):
    k, code = 0.5523 * r, f"{x + r:.2f} {y:.2f} m"
    for a, b in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        for p, q in ((r * a - k * b, r * b + k * a), (k * a - r * b, k * b + r * a), (-r * b, r * a)):
            code += f" {x + p:.2f} {y + q:.2f}"
        code += " c"
    return code + " h"


def circles(state, count, size, light, clipped, own=False):
    """light: no colour has less of any ink. Around small circles the boxes are as large as the page. own: the
    circles themselves are filled within their clips."""
    r, code = Random(1), [PAPER]
    for _ in range(count):
        x, y = r.uniform(0.2 * SIDE, 0.8 * SIDE), r.uniform(0.2 * SIDE, 0.8 * SIDE)
        shape = circle(x, y, 0.4 * size)
        box = f"{x - size / 2:.2f} {y - size / 2:.2f} {size} {size}" if size > 50 else f"0 0 {SIDE} {SIDE}"
        fill = f"W n {shape if own else box + ' re'} f" if clipped else "f"
        color = " ".join(f"{r.uniform(light, 1):.3f}" for _ in range(3))
        code.append(f"{color} rg q {shape} {fill} Q")
    veil = "/Subtype /Form /BBox [0 0 1000 1000] /Group << /S /Transparency /CS /DeviceGray >>"
    names = f"/ExtGState << /M << {state} >> >>"
    return document("\n".join(code), [stream(".5 g 0 0 1000 1000 re f", veil)], names, size=(SIDE, SIDE))


def own_circles(state, count, size, light, clipped):
    return circles(state, count, size, light, clipped, True)


def stars(state, count, corners, clipped):
    """Each fills the outline of its own clip, or they fill boxes that lie within one clip at each place."""
    r, places, marks = Random(3), [], []
    for x, y, size in ((260, 260, 250), (740, 300, 230), (450, 740, 240)):
        turns = [(size * (1 if i % 2 else 0.6), pi * i / corners) for i in range(2 * corners)]
        points = [f"{x + q * cos(a):.2f} {y + q * sin(a):.2f}" for q, a in turns]
        places.append(f"{points[0]} m " + " ".join(p + " l" for p in points[1:]) + " h")
    for i in range(count):
        marks.append((i % len(places), " ".join(f"{r.random():.3f}" for _ in range(3)) + " rg"))
    if clipped:
        code = [f"q {places[k]} W* n {color} {places[k]} f Q" for k, color in marks]
    else:
        code = [f"q {p} W* n {' '.join(f'{c} 0 0 1000 1000 re f' for i, c in marks if i == k)} Q"
                for k, p in enumerate(places)]
    return document("\n".join([PAPER, *code]), [], f"/ExtGState << /M << {state} >> >>", size=(SIDE, SIDE))


def lines(state, count, dash, clipped):
    """Lines with dashes, each within a clip that is no box, but looks like one on the page."""
    r, code = Random(4), [PAPER]
    for i in range(count):
        points = [f"{r.uniform(-300, 1300):.1f} {r.uniform(-300, 1300):.1f}" for _ in range(20)]
        color = " ".join(f"{r.random():.3f}" for _ in range(3))
        side = f"{SIDE + 10} -10 l {'1200 500 l ' if clipped else ''}{SIDE + 10} {SIDE + 10} l"
        clip = f"{100 + i} -10 m {side} {100 + i} {SIDE + 10} l h W n"
        code.append(f"q {clip} {color} RG {dash} d {points[0]} m {' '.join(p + ' l' for p in points[1:])} S Q")
    return document("\n".join(code), [], f"/ExtGState << /M << {state} >> >>", size=(SIDE, SIDE))


def pictures(state, count, turned):
    """Turned to the left: the first row of samples becomes the first column, from below."""
    r, code, n = Random(2), [PAPER], SAMPLES // 20
    cells = [[bytes(r.randrange(256) for _ in range(3)) for _ in range(n)] for _ in range(n)]
    if not turned:
        cells = [[cells[x][n - 1 - y] for x in range(n)] for y in range(n)]
    rows = b"".join(b"".join(20 * c for c in row) * 20 for row in cells)
    for _ in range(count):
        w, h, x, y = (r.uniform(a, b) for a, b in ((200, 500), (200, 500), (0, 500), (0, 500)))
        place = f"0 {h:.2f} {-w:.2f} 0 {x + w:.2f} {y:.2f}" if turned else f"{w:.2f} 0 0 {h:.2f} {x:.2f} {y:.2f}"
        code.append(f"q {place} cm /I Do Q")
    kind = f"/Subtype /Image /Width {SAMPLES} /Height {SAMPLES} /BitsPerComponent 8 /ColorSpace /DeviceRGB"
    names = f"/ExtGState << /M << {state} >> >> /XObject << /I 4 0 R >>"
    return document("\n".join(code), [stream(rows, kind)], names, size=(SIDE, SIDE))


def covered(work, binary):
    """A containing rectangle paints the clip, including its holes. A partial one still cuts it."""
    rings = circle(48, 48, 39.3) + " " + circle(48, 48, 11.7)
    body = ".7 .8 .9 rg 0 0 96 96 re f /M gs .2 .3 .4 rg "
    resources = "/ExtGState << /M << /BM /Multiply /ca .65 >> >>"

    def picture(code):
        pdf = document(body + rings + " " + code, resources=resources, size=(96, 96))
        out = render(work, binary, pdf, 96)
        assert out
        return out[2]

    full = picture("f*")
    assert full == picture("W* n 0 0 96 96 re f")
    assert picture("f") == picture("W n 96 96 -96 -96 re f*")
    partial = picture("W* n 0 0 48 96 re f")
    moved = picture("W* n 1 0 0 1 48 0 cm 0 0 96 96 re f")
    sample = lambda row, x: row[3 * (48 * 96 + x)]
    assert sample(full, 23) == sample(partial, 23) < sample(moved, 23)
    assert sample(full, 73) == sample(moved, 73) < sample(partial, 73)
    assert sample(full, 48) == sample(full, 2)


def draw(work, binary, pdf):
    before = getrusage(RUSAGE_CHILDREN).ru_utime
    result = render(work, binary, pdf, SIDE, 60)
    assert result, "no picture"
    return result[2], getrusage(RUSAGE_CHILDREN).ru_utime - before


if __name__ == "__main__":
    kinds = [
        (circles, "/BM /Multiply", 200, 900, 0.96),
        (circles, "/BM /Luminosity", 200, 700, 0),
        (circles, "/ca .5", 600, 300, 0),
        (circles, "/SMask << /S /Luminosity /G 4 0 R >>", 1000, 20, 0),
        (own_circles, "/ca .9", 600, 300, 0),
        (stars, "/ca .5", 60, 20),
        (lines, "/BM /Multiply", 60, "[1 2] 0"),
        (pictures, "/BM /Darken", 100),
    ]
    with tempfile.TemporaryDirectory() as folder:
        covered(folder, sys.argv[1])
        for write, state, *rest in kinds:
            (one, long), (other, short) = (draw(folder, sys.argv[1], write(state, *rest, way)) for way in (True, False))
            if write is own_circles:
                assert one == other, "a path painted inside its own outline should have just one edge"
            off = [abs(a - b) for a, b in zip(one, other)]
            mean, most = sum(off) / len(off), max(off)
            slack = 1 if write is lines else 0.1  # the thin ones are all edge, and counted by samples within clips
            assert mean < slack and most < 25, f"{state}: {mean:.2f} levels off, at most {most}"
            assert long < 3 * short + 1, f"{state}: {long:.1f} s and not {short:.1f} s"
    print("Marks within circles, stars in turn, dashes and turned pictures passed")
