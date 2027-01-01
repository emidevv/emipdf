#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A tiling with cells smaller than a pixel is a tint, the mean of its cell, whatever
is in the cell, however the lattice lies and how often the tiling is used. With
larger cells the picture still has this mean."""

from math import cos, radians, sin
from pdfwriter import document, render, stream
import sys
import tempfile

SIDE = 40
BOX = "/BBox [0 0 100 100] "
FORM = "/Type /XObject /Subtype /Form " + BOX
TILE = "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /Resources 4 0 R "
SMALL = TILE + "/XStep 20 /YStep 20 /BBox [0 0 20 20]"
EXTRA = [
    "<< /ExtGState << /Half << /ca .5 /CA .5 >> /Soft << /SMask << /S /Luminosity /G 5 0 R >> >> >> "
    "/XObject << /Form 6 0 R /Image 7 0 R >> /Pattern << /Small 8 0 R >> "
    "/Shading << /Ramp << /ShadingType 2 /ColorSpace /DeviceGray /Coords [0 0 100 0] "
    "/Function << /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [1] /N 1 >> >> >> >>",
    stream("1 g 0 0 100 60 re f", FORM + "/Group << /S /Transparency /CS /DeviceGray >>"),
    stream("0 0 50 100 re f", FORM),
    stream(bytes((0, 60, 120, 240)), "/Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceGray /BitsPerComponent 8"),
    stream("0 0 20 5 re f", SMALL),
]
# What a cell draws, how much light is left, and its box if that is not the cell.
WIDE = "/BBox [-400 -400 500 500] "
CELLS = {
    "bar": ("0 0 25 100 re f", 0.75),
    "grid": ("10 w 0 50 m 100 50 l 50 0 m 50 100 l S", 0.81),
    "small mark in a wide box": ("30 30 50 50 re f", 0.75, WIDE),
    "bar over the next cells": ("60 0 90 50 re f", 0.55, WIDE),
    "form with an opacity": ("/Half gs /Form Do", 0.75),
    "opacity over itself": ("/Half gs 0 0 50 100 re f 0 0 100 50 re f", 0.5625),
    "soft mask": ("/Soft gs 0 0 50 100 re f", 0.7),
    "picture": ("100 0 0 100 0 0 cm /Image Do", 420 / 4 / 255),
    "shading": ("/Ramp sh", 0.5),
    "tiling": ("/Pattern cs /Small scn 0 0 100 100 re f", 0.75),
}
USES = {
    "once": f"0 0 {SIDE} {SIDE} re f",
    "often": " ".join(f"{x} {y} 5 10 re f" for x in range(0, SIDE, 5) for y in range(0, SIDE, 10)),
    "triangles": f"0 0 m {SIDE} 0 l {SIDE} {SIDE} l h 0 0 m {SIDE} {SIDE} l 0 {SIDE} l h f",
    "stroke": f"{SIDE} w 0 {SIDE // 2} m {SIDE} {SIDE // 2} l S",
}
C, S = cos(radians(31)), sin(radians(31))
LATTICES = {
    "upright": (1, 0, 0, 1),
    "mirrored": (-1, 0, 0, 1),
    "on its side": (0, 1, -1, 0),
    "turned": (C, S, -S, C),
    "skewed": (1, 0.2, 0.7, 1),
    "narrow": (0.125, 0, 0, 1),
}


def page(lattice, step):
    """Each cell of CELLS in a row of windows, one for each of USES."""
    code, patterns, names = [], [], []
    for row, (code_in_cell, _, *box) in enumerate(CELLS.values()):
        a, b, c, d = (0.01 * step * v for v in LATTICES[lattice])
        sign = "-" if row % 2 else ""
        patterns.append(
            stream(
                code_in_cell,
                f"{TILE}/XStep 100 /YStep {sign}100 {box[0] if box else BOX}/Matrix [{a:.9f} {b:.9f} {c:.9f} {d:.9f} .3 .6]",
            )
        )
        names.append(f"/P{row} {4 + len(EXTRA) + row} 0 R")
        for column, use in enumerate(USES.values()):
            code.append(f"q 1 0 0 1 {column * SIDE} {row * SIDE} cm /P{row} scn /P{row} SCN {use} Q")
    code = "/Pattern cs /Pattern CS " + "\n".join(code)
    return document(code, EXTRA + patterns, f"/Pattern << {' '.join(names)} >>", (len(USES) * SIDE, len(CELLS) * SIDE))


def empty(work, binary):
    """Cells with nothing in them, whose boxes hold up to 10^16 steps, leave the page as it is."""
    ground, use = "1 .5 0 rg 0 0 40 40 re f", "/Pattern cs /P0 scn 0 0 40 40 re f"
    for box, step in (("0 0 1000000000000 10", 10), ("0 0 1000000 1000000", 0.01)):
        cell = stream("", f"{TILE}/XStep {step} /YStep {step} /BBox [{box}]")
        plain, tiled = (
            render(work, binary, document(code, EXTRA + [cell], f"/Pattern << /P0 {4 + len(EXTRA)} 0 R >>", (40, 40)), 40)
            for code in (ground, f"{ground} {use}")
        )
        if not plain or tiled != plain:
            yield "empty cell", box, step


def arches(work, binary):
    # For each cubic, x(t) = 27 (3t² - 2t³) from the end of the chord.
    # Integrating y dx gives 3/10 of the width times the sum of the two control heights.
    shape = "10.3 43.6 m 10.3 59.6 37.3 67.6 37.3 43.6 c 37.3 35.6 10.3 40.6 10.3 43.6 c h"
    target = 4 * 0.3 * 27 * (16 + 24 + 8 + 3)
    for op in ("f", "W n 0 0 96 96 re f"):
        pattern = stream(f"{shape} {op}", TILE + "/XStep 96 /YStep 96 /BBox [0 0 96 96]")
        pdf = document("/Pattern cs /P scn 0 0 192 192 re f", ["<< >>", pattern], "/Pattern << /P 5 0 R >>", (192, 192))
        picture = render(work, binary, pdf, 192)
        if not picture:
            yield "curved cells", op, "no picture"
        else:
            w, h, rgb = picture
            area = w * h - sum(rgb[::3]) / 255
            if abs(area - target) > target / 2000:
                yield "curved cells", op, area, target


def main(binary):
    faults = []
    with tempfile.TemporaryDirectory() as work:
        faults += empty(work, binary)
        faults += arches(work, binary)
        for lattice in LATTICES:
            for step in (0.0251, 0.16, 0.8, 2.5, 8):
                picture = render(work, binary, page(lattice, step), len(CELLS) * SIDE)
                if not picture:
                    faults.append((lattice, step, "no picture"))
                    continue
                w, h, rgb = picture
                for row, (name, (_, light, *_)) in enumerate(CELLS.items()):
                    for column, use in enumerate(USES):
                        top, left = h - (row + 1) * SIDE, column * SIDE
                        grey = [v for y in range(top, top + SIDE) for v in rgb[3 * (y * w + left) : 3 * (y * w + left + SIDE)]]
                        mean = sum(grey) / len(grey)
                        far = max(255 * light - min(grey), max(grey) - 255 * light) if step < 0.1 and lattice != "narrow" else 0
                        if abs(mean - 255 * light) > (1 if step < 2 else 2.5) or far > 3:
                            faults.append((lattice, step, name, use, round(255 * light, 1), round(mean, 1), round(far, 1)))
    for fault in faults:
        print(*fault)
    assert not faults
    print("Fine cells passed")


if __name__ == "__main__":
    main(sys.argv[1])
