# SPDX-License-Identifier: AGPL-3.0-or-later
"""Thousands of marks on one place under clips look like others that show the same, and must not cost much more: small
ones within a clip that they do not touch, in forms of their own or all in the page, some of them translucent groups,
clips that shrink, each with a mark over the page, in states of their own, ten in one state or all within each other,
or with a small form in each, small clips within a very long one, small translucent loops, each in a circle, circles
with half a box in each, triangles that make up one area, and large letters that are clips, each with a box in it. Rings
that a form draws take little memory, and so do marks on an opaque ground that has one in a blend mode behind them, and
tiny labels in a knockout group."""

from math import cos, pi, sin
from random import Random
from resource import RUSAGE_CHILDREN, getrusage
import sys
import tempfile
from pdfwriter import document, render, stream

SIDE = 1000
HALF = "/ExtGState << /Half << /ca .5 /CA .5 >> >>"


def polygon(x, y, r, corners):
    points = ((x + r * cos(2 * pi * i / corners), y + r * sin(2 * pi * i / corners)) for i in range(corners))
    return " l ".join(f"{a:.2f} {b:.2f}" for a, b in points).replace(" l ", " m ", 1) + " l h"


def forms(count, clip):
    r = Random(1)
    lines = [f"{i / 2} .5 .2 RG 5 w {r.uniform(250, 350):.1f} 400 m {r.uniform(250, 350):.1f} 440 l S" for i in range(3)]
    box = f"/Type /XObject /Subtype /Form /BBox [0 0 {SIDE} {SIDE}] /Resources << >>"
    calls = " ".join(f"/X{r.randrange(3)} Do" for _ in range(count))
    names = "/XObject << /X0 4 0 R /X1 5 0 R /X2 6 0 R >>"
    return document(calls, [stream(f"q {clip} {line} Q", box) for line in lines], names, size=(SIDE, SIDE))


def dots(count, clip):
    r = Random(2)
    marks = (
        f"{r.random():.2f} {r.random():.2f} .5 rg {polygon(r.uniform(300, 303), 400.5, 0.4, 24)} f" for _ in range(count)
    )
    return document(f"q {clip} " + "\n".join(marks) + " Q", size=(SIDE, SIDE))


def star(size):
    points = (size * (0.5, 1)[k & 1] for k in range(10))
    lines = " l ".join(f"{500 + a * cos(pi * k / 5):.3f} {500 + a * sin(pi * k / 5):.3f}" for k, a in enumerate(points))
    return lines.replace(" l ", " m ", 1) + " l h"


def circle(size, at=500):
    k = 0.5523 * size
    ends = ((size, k, k, size), (-k, size, -size, k), (-size, -k, -k, -size), (k, -size, size, -k))
    to = ((0, size), (-size, 0), (0, -size), (size, 0))
    curves = (" ".join(f"{at + v:.3f}" for v in (*e, *t)) + " c" for e, t in zip(ends, to))
    return f"{at + size:.3f} {at} m {' '.join(curves)} h"


def shrinking(count, every, outline):
    """Clips one within the other, each with a fill of the page, or so many of them at a time."""
    r = Random(3)
    parts = ["q"]
    for i in range(count):
        parts.append("Q q" * bool(every and i and i % every == 0))
        color = f"{r.random():.2f} {r.random():.2f}"
        parts.append(f"{outline(480 * (1 - i / count))} W n {color} .5 rg 0 0 1000 1000 re f")
    return document("\n".join(parts) + " Q", size=(SIDE, SIDE))


def stars(count, every):
    return shrinking(count, every, star)


def circles(count, every):
    return shrinking(count, every, circle)


def emblems(count, form):
    r = Random(6)
    marks = ".3 .7 .2 rg -20 -20 40 40 re f .1 .1 .1 rg -5 -5 30 9 re f"
    emblem = stream(marks, "/Type /XObject /Subtype /Form /BBox [-50 -50 50 50]")
    parts = []
    for i in range(count):
        x, y = r.uniform(400, 600), r.uniform(400, 600)
        shown = "/E Do" if form else marks
        parts.append(f"{star(480 * (1 - i / count))} W n q 1 0 0 1 {x:.2f} {y:.2f} cm {shown} Q")
    return document("\n".join(parts), [emblem], "/XObject << /E 4 0 R >>", size=(SIDE, SIDE))


def coast(count, clips):
    r = Random(7)
    parts = [polygon(500, 500, 480, 4 * count) + " W n"]
    for i in range(count):
        x, y, size = r.uniform(150, 800), r.uniform(150, 800), r.uniform(5, 40)
        flag = f"{x:.1f} {y:.1f} m {x + size:.1f} {y + size / 2:.1f} l {x:.1f} {y + size:.1f} l h"
        color = f"{r.random():.1f} {r.random():.1f} .5 rg"
        parts.append(f"q {flag} W n {color} 0 0 {SIDE} {SIDE} re f Q" if clips and i % 2 else f"{color} {flag} f")
    return document("\n".join(parts), size=(SIDE, SIDE))


def loops(count, clips):
    r = Random(8)
    form = "/Type /XObject /Subtype /Form /BBox [-50 -50 50 50] /Group << /S /Transparency >> /Resources"
    loop = stream("q /Half gs 0 .5 .7 RG 4 w -20 -20 m -40 40 40 40 20 -20 c s Q", f"{form} << {HALF} >>")
    around = f"{circle(48, 0)} W n" if clips else ""
    parts = []
    for _ in range(count):
        a, x, y = r.uniform(0, 2 * pi), r.uniform(400, 600), r.uniform(400, 600)
        c, d = 0.3 * cos(a), 0.3 * sin(a)
        parts.append(f"q {c:.3f} {d:.3f} {-d:.3f} {c:.3f} {x:.1f} {y:.1f} cm {around} /L Do Q")
    return document("\n".join(parts), [loop], "/XObject << /L 4 0 R >>", size=(SIDE, SIDE))


def halves(count, clips):
    r = Random(8)
    parts = []
    for _ in range(count):
        size = r.uniform(4, 10)
        _, left, below, *_ = circle(size, 0).split(" c")
        half = f"{circle(size, 0)} W n -11 -11 11 22 re f" if clips else f"0 {size:.3f} m{left} c{below} c h f"
        color, x, y = f"{r.random():.2f} {r.random():.2f} .5 rg", r.uniform(0, SIDE), r.uniform(0, SIDE)
        parts.append(f"q 1 0 0 1 {x:.1f} {y:.1f} cm {color} {half} Q")
    parts.append("/Screen gs .2 .1 0 rg 200 200 500 500 re f")
    return document("\n".join(parts), (), "/ExtGState << /Screen << /BM /Screen >> >>", (SIDE, SIDE))


def triangles(count, clips):
    r = Random(9)
    n = int((count / 2) ** 0.5)
    place = lambda k: f"{SIDE * (k + 0.6 * (0 < k < n) * (r.random() - 0.5)) / n:.2f}"
    at = [[f"{place(i)} {place(j)}" for i in range(n + 1)] for j in range(n + 1)]
    parts = [] if clips else [f".2 .4 .6 rg 0 0 {SIDE} {SIDE} re f"]
    for low, high in zip(at, at[1:]) if clips else ():
        for a, b, c, d in zip(low, low[1:], high[1:], high):
            parts += (f"q {a} m {one} l {two} l h W n 9 0 0 9 {a} cm /S sh Q" for one, two in ((b, c), (c, d)))
    flat = "/Function << /FunctionType 2 /Domain [0 1] /N 1 /C0 [.2 .4 .6] /C1 [.2 .4 .6] >>"
    steep = f"<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 1 1] /Extend [true true] {flat} >>"
    return document("\n".join(parts), (), f"/Shading << /S {steep} >>", (SIDE, SIDE))


def rings(count):
    r = Random(4)
    ring = stream(
        "3 0 m 3 1.66 1.66 3 0 3 c -1.66 3 -3 1.66 -3 0 c -3 -1.66 -1.66 -3 0 -3 c 1.66 -3 3 -1.66 3 0 c h S",
        "/Type /XObject /Subtype /Form /BBox [-4 -4 4 4]",
    )
    calls = (f"q 1 0 0 1 {r.uniform(0, SIDE):.2f} {r.uniform(0, SIDE):.2f} cm /R Do Q" for _ in range(count))
    return document("\n".join(calls), [ring], "/XObject << /R 4 0 R >>", size=(SIDE, SIDE))


def grounded(count):
    r = Random(6)
    parts = [f".9 1 1 rg 0 0 {SIDE} {SIDE} re f"]
    for _ in range(count):
        x, y, w, h = r.uniform(0, 990), r.uniform(0, 990), r.uniform(3, 14), r.uniform(3, 14)
        parts.append(f"{r.random():.1f} {r.random():.1f} .5 rg {x:.1f} {y:.1f} {w:.1f} {h:.1f} re f")
    parts.append("/Screen gs 200 200 500 500 re f")
    return document("\n".join(parts), (), "/ExtGState << /Screen << /BM /Screen >> >>", (SIDE, SIDE))


def knocking(count):
    r = Random(7)
    places = (f"{r.uniform(0, 990):.1f} {r.uniform(0, 990):.1f}" for _ in range(count))
    text = "\n".join(f"BT /F .8 Tf {at} Td (ab) Tj ET" for at in places)
    font = "/Resources << /Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >>"
    fields = f"/Type /XObject /Subtype /Form /BBox [0 0 {SIDE} {SIDE}] {font} /Group << /S /Transparency /K true >>"
    page = f".9 1 1 rg 0 0 {SIDE} {SIDE} re f 0 g /G Do"
    return document(page, [stream(text, fields)], "/XObject << /G 4 0 R >>", (SIDE, SIDE))


def groups(count, clip):
    r = Random(4)
    parts = [f".{i % 7} .{i % 8} .{i % 9} rg {450 + i % 20 * 15} {510 + i // 20 * 15} 15 15 re f" for i in range(400)]
    parts.append(f"q {clip}")
    for i in range(count // 2):
        x, y, u, v = (r.uniform(k, 300 + k) for k in (450, 510, 450, 510))
        parts.append(f"{r.random():.2f} .5 .3 rg {x:.2f} {y:.2f} {r.uniform(1, 7):.2f} {r.uniform(1, 7):.2f} re f")
        parts.append(f"q /Half gs 1 0 0 1 {u:.2f} {v:.2f} cm /G Do Q")
    form = "/Type /XObject /Subtype /Form /BBox [0 0 9 9] /Group << /S /Transparency >>"
    group = stream(".9 .2 .1 rg 0 0 5 5 re f 0 .5 .8 rg 2 2 6 5 re f", form)
    return document("\n".join(parts) + " Q", [group], f"/XObject << /G 4 0 R >> {HALF}", size=(SIDE, SIDE))


def letters(count, clip):
    r = Random(5)
    parts = []
    for i in range(count):
        x, y = r.uniform(-50, 900), r.uniform(-50, 900)
        text = f"/F 200 Tf {x:.2f} {y:.2f} Td ({'ABg8'[r.randrange(4)]}) Tj ET"
        color = f"{r.random():.2f} {r.random():.2f} .5 rg"
        shown = f"BT 7 Tr {text} {color} {x - 50:.2f} {y - 60:.2f} 320 320 re f" if clip else f"BT {color} {text}"
        parts.append(f"q {'/Half gs' * (i % 2)} {shown} Q")
    font = "/Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >>"
    return document("\n".join(parts), (), f"{font} {HALF}", (SIDE, SIDE))


def draw(work, binary, pdf):
    before = getrusage(RUSAGE_CHILDREN).ru_utime
    result = render(work, binary, pdf, SIDE, 60)
    assert result, "no picture"
    return result[2], getrusage(RUSAGE_CHILDREN).ru_utime - before


if __name__ == "__main__":
    clip = polygon(600, 660, 500, 200) + " W n"
    ring = f"{polygon(600, 660, 500, 200)} {polygon(200, 660, 50, 20)} W* n"
    cases = (
        (forms, 2000, clip, 10, 0.01),
        (dots, 18000, clip, 10, 0.01),
        (stars, 5000, 1, 10, 0.01),
        (circles, 8000, 10, 10, 0.05),
        (emblems, 2000, "a form", 5, 0.01),
        (coast, 30000, "clips", 10, 0.05),
        (loops, 2000, "clips", 4, 0.05),
        (groups, 40000, ring, 2, 0.05),
        (halves, 50000, "clips", 5, 0.1),
        (triangles, 20000, "clips", 10, 0.1),
        (letters, 1000, "clips", 3, 0.05),
    )
    with tempfile.TemporaryDirectory() as folder:
        # These come first, as the system only tells the most that any of them took.
        for write, count in ((rings, 60000), (grounded, 100000), (knocking, 100000)):
            draw(folder, sys.argv[1], write(count))
            memory = getrusage(RUSAGE_CHILDREN).ru_maxrss >> (20 if sys.platform == "darwin" else 10)
            assert memory < 100, f"{write.__name__}: {memory} MB"
        for write, count, way, times, most in cases:
            (one, long), (other, short) = (draw(folder, sys.argv[1], write(count, what)) for what in (way, 0))
            mean = sum(abs(a - b) for a, b in zip(one, other)) / len(one)
            assert mean < most, f"{count} {write.__name__}: {mean:.3f} levels off"
            assert long < times * short + 1, f"{count} {write.__name__}: {long:.1f} s and not {short:.1f} s"
    print("Heaps of marks under clips passed")
