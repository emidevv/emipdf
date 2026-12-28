#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Marks with blend modes, masks and states of their own before, within and behind a long run of others. The page
has to look like the run alone beside those marks alone, and to need no more memory than the run."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zlib

from pdfwriter import document, stream

MODES = (
    "Normal Multiply Screen Overlay Darken Lighten ColorDodge ColorBurn "
    "HardLight SoftLight Difference Exclusion Hue Saturation Color Luminosity"
).split()
FORM = "/Type /XObject /Subtype /Form /BBox [0 0 8 8] "
GROUP = FORM + "/Group << /S /Transparency /I %s /CS /DeviceRGB >> "
OBJECTS = [  # from number 4 on
    stream(".25 g 0 0 8 8 re f 1 g 0 0 4 8 re f", GROUP % "true" + "/Resources << >>"),  # a mask
    stream(".9 .2 .1 rg 0 0 5 8 re f", FORM + "/Resources << >>"),
    stream(
        "/Screen gs .1 .3 .9 rg 0 0 5 8 re f",
        GROUP % "false" + "/Resources << /ExtGState << /Screen << /BM /Screen >> >> >>",
    ),
    stream(
        bytes(range(40, 160, 10)),
        "/Type /XObject /Subtype /Image /Width 2 /Height 2 /BitsPerComponent 8 /ColorSpace /DeviceRGB",
    ),
    "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1 1] /FontMatrix [1 0 0 1 0 0] /FirstChar 97 /LastChar 97 "
    "/Widths [1] /Encoding << /Differences [97 /a] >> /CharProcs << /a 10 0 R >> /Resources << >> >>",
    stream("1 0 0 0 1 1 d1 0 0 1 1 re f"),
    stream(".1 .3 .9 rg 0 0 5 8 re f", GROUP % "false" + "/Resources << >>"),
]
STATES = {mode: f"/BM /{mode}" for mode in MODES}
STATES |= {
    "Half": "/ca .5 /CA .5",
    "Mask": "/SMask << /S /Luminosity /G 4 0 R >>",
    "Dash": "/D [[2 2] 0]",
    "Other": "/Type /ExtGState /SA true /OP false /op false /OPM 0 /AIS false /TK true /SMask /None",
}
SIDE = 96  # The run has the left half, 72 cells of 8 by 8 the right one.


def company(modes):
    """Marks that are not like the run, and what they use. Without modes none of them has to know where there is
    nothing but paper below it."""
    states = [name for name in STATES if modes or name not in MODES or name in ("Normal", "Multiply")]
    ink = " 1 0 0 1 0 0 cm .8 .3 .6 rg .2 .7 .4 RG "
    square = ink + "0 0 5 8 re f"
    framed = ink + "2 w 1 1 4 6 re B"
    marks = [f"/{name} gs" + kind for name in states for kind in (square, framed, " 4 0 0 8 0 0 cm /Image Do", " /Plain Do")]
    marks += [
        "/Half gs 1 0 0 1 400000000 0 cm" + square,  # far away
        "/Half gs 99999 M" + framed,
        "/Half gs" + ink + "0 0 m 5 0 l 5 8 l 0 8 l h f",
        "/Mask gs /Open Do" if modes else "/Open Do",
    ]
    code = (f"q 1 0 0 1 {48 + 8 * (i % 6)} {8 * (i // 6 % 12)} cm q {mark} Q Q\n" for i, mark in enumerate(marks))
    return "".join(code), (
        "/ExtGState << " + " ".join(f"/{name} << {STATES[name]} >>" for name in states) + " >> "
        f"/XObject << /Plain 5 0 R /Open {6 if modes else 11} 0 R /Image 7 0 R >> /Font << /F 8 0 R /T 9 0 R >>"
    )


def places(step, count, once=False):
    """Corners of the squares of a run, line by line and again, or each once and all others beside the page."""
    across, up = 40 // step, 88 // step
    every = count // (across * up)
    for i in range(count):
        n = i // every if once else i
        aside = 200 * (once and (i % every > 0 or n >= across * up))
        yield 4 + step * (n % across) + aside, 4 + step * (n // across % up), i % 7 + 1


def runs():
    """Long runs of like marks in the left half of the page."""
    yield "tiny", "".join(f".{i} .5 .2 rg {x} {y} 1 1 re f\n" for x, y, i in places(1, 50000))
    yield "small", "".join(f".{i} .5 .2 rg {x} {y} 3 3 re f\n" for x, y, i in places(4, 50000))
    square = "{x} {y} m {r} {y} l {r} {t} l {x} {t} l h f\n"
    marks = (f".{i} .5 .2 rg " + square.format(x=x, y=y, r=x + 3, t=y + 3) for x, y, i in places(4, 50000))
    yield "polygons", "".join(marks)
    for name in "FT":
        label = f"BT /{name} 3 Tf %d %d Td (a) Tj ET\n"
        yield "font " + name, ".1 .2 .6 rg\n" + "".join(label % (x, y) for x, y, _ in places(4, 50000, True))
    yield "dots", "1 J .8 w .7 .1 .4 RG\n" + "".join(f"{x} {y} m {x} {y} l S\n" for x, y, _ in places(2, 50000, True))
    yield "lines", "".join(f"q .{i} .5 .2 RG 1 w {x} {y}.5 m {x + 3} {y}.5 l S Q\n" for x, y, i in places(4, 400000))
    yield "large", "".join(f"BT /F 3 Tf 1 0 0 1 {x} {y} Tm (a) Tj ET\n" for x, y, _ in places(4, 1000000, True))
    # Wherever such a text is divided, a path goes on. Every other one closes none of its parts.
    curve = "{x}.000 {y}.000 m {r}.000 {y}.000 {r}.000 {t}.000 {x}.000 {t}.000 c {h} "
    corners = enumerate(places(4, 600000, True))
    curves = [curve.format(x=x, y=y, r=x + 3, t=y + 3, h="h "[i % 2]) for i, (x, y, _) in corners]
    for name, many in ("paths", 1500), ("long paths", 12):
        yield name, "".join(f".{i % 7 + 1} .5 .2 rg {''.join(curves[i::many])}f\n" for i in range(many))


# Python started this file with much memory of its own, and a process inherits the peak of its parent.
METER = """
import os, sys
with open(os.devnull, "w") as null:
    quiet = [(os.POSIX_SPAWN_DUP2, null.fileno(), 1)]
    _, status, usage = os.wait4(os.posix_spawn(sys.argv[1], sys.argv[1:], os.environ, file_actions=quiet), 0)
print(status, usage.ru_maxrss)
"""


def draw(work, binary, codes, resources, pack=stream, objects=OBJECTS):
    """The picture, and the memory that it took in MB."""
    path, prefix = Path(work) / "case.pdf", Path(work) / "out"
    image = prefix.with_name("out_p1.ppm")
    image.unlink(missing_ok=True)
    path.write_bytes(document(codes, objects, resources, (SIDE, SIDE), pack=pack))
    command = [sys.executable, "-S", "-c", METER, Path(binary).resolve(), path, str(SIDE), prefix, "1"]
    status, peak = map(int, subprocess.check_output(command).split())
    assert not status and image.exists(), "refused"
    return image.read_bytes().split(b"\n", 3)[3], peak / (1 << 20 if sys.platform == "darwin" else 1024)


def stored(code):
    """So that a text is as long in the file."""
    return stream(zlib.compress(code.encode("ascii"), 0), "/Filter /FlateDecode", compress=False)


def halves(left, right):
    row = 3 * SIDE
    return b"".join(left[at : at + row // 2] + right[at + row // 2 : at + row] for at in range(0, SIDE * row, row))


def comes_again(work, binary):
    """A form with letters is drawn so often that the page is painted in parts, and once more in a later one."""
    letters = "".join(f"BT /F 6 Tf {x} {y} Td (ab) Tj ET {x} {y + 7} 2 2 re f\n" for x in range(0, 100, 10) for y in range(0, 100, 10))
    objects = OBJECTS + [stream(letters, FORM.replace("8 8", "100 100") + "/Resources << /Font << /F 8 0 R >> >>")]
    pixel = "0 0 m " + "6.25 0 l 6.25 6.25 l 0 6.25 l 0 0 l " * 25 + "f"  # many times around it
    paths = "".join(f"q .{i % 9 + 1} g 1 0 0 1 {100 + i % 64 * 6.25} {200 + i // 64 * 6.25} cm {pixel} Q\n" for i in range(900))
    page = ".16 0 0 .16 0 0 cm\n", paths + "q 1 0 0 1 100 100 cm /Letters Do Q\n" + paths
    often = "q 1 0 0 1 599 599 cm /Letters Do Q\n" * 5300  # in the pixel at the corner
    once, more = (
        draw(work, binary, [page[0] + before, page[1]], "/XObject << /Letters 12 0 R >>", objects=objects)[0]
        for before in ("", often)
    )
    assert max(abs(a - b) for i, (a, b) in enumerate(zip(once, more)) if i // 3 != SIDE - 1) <= 2, "a form comes again"


def main(binary):
    ground = f"q .3 .6 .9 rg 0 0 {SIDE} {SIDE} re f Q\n"
    count = 0
    with tempfile.TemporaryDirectory(prefix="emipdf-company-") as work:
        for name, run in runs():
            long = name in ("lines", "large", "paths", "long paths")
            lines = run.splitlines(True)
            first, second = ("".join(v) for v in (lines[: len(lines) // 2], lines[len(lines) // 2 :]))
            pack = stored if long and name != "lines" else stream
            for below, modes in ((ground, True), ("", False)) if long else ((ground, True), ("", False), ("", True)):
                guests, use = company(modes)
                alone, _ = draw(work, binary, [below + guests], use)
                usual, room = draw(work, binary, [below, "q " + run, "Q"], use, pack)
                parted, _ = draw(work, binary, [below, "q " + first, "q 0 0 m h f Q\n" + second, "Q"], use, pack)
                ways = {
                    "before": ([below, guests, "q " + run, "Q"], usual),
                    "within": ([below, "q " + first, "q 0 J 1 w " + guests + "Q\n" + second, "Q"], parted),
                    "behind": ([below, "q " + run, "Q\n", guests], usual),
                }
                for place, (codes, left) in ways.items():
                    case = name, bool(below), modes, place
                    picture, peak = draw(work, binary, codes, use, pack)
                    gap = max(abs(a - b) for a, b in zip(picture, halves(left, alone)))
                    assert gap <= (4 if "F" in name else 2), (case, gap)
                    assert not long or peak < 1.3 * room + 40, (case, peak, room)
                    count += 1
        comes_again(work, binary)
    print(f"{count} pages with a long run and other marks look like both")


if __name__ == "__main__":
    main(sys.argv[1])
