#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tiny periodic paint tests with exact analytical solutions."""

from pathlib import Path
import tempfile
import sys
import time
from pdfwriter import document, render, stream


def pattern(box, steps, content, matrix="1 0 0 1 0 0", resources="", *, tiling=2, paint=1):
    return stream(
        content,
        f"/Type /Pattern /PatternType 1 /PaintType {paint} /TilingType {tiling} "
        f"/BBox [0 0 {box}] /XStep {steps[0]} /YStep {steps[1]} "
        f"/Matrix [{matrix}] /Resources << {resources} >>",
    )


def fixtures():
    strips = " ".join(f"{i / 512:.12f} 0 .0009765625 1 re" for i in range(512)) + " f"
    yield pattern("1 1", (1, 1), strips, ".1 0 0 .1 .027 .02"), (128,) * 3
    yield (
        pattern(
            ".0625 1000",
            (0.0625, 1000),
            "0 0 m .0125 0 l .0125 600 l .0125 1000 l 0 1000 l h "
            ".025 0 m .0625 0 l .0625 400 l .0624 1000 l .025 1000 l h f",
        ),
        (51,) * 3,
    )
    yield pattern(".0625 1000", (0.0625, 1000), ".0125 0 .0375 1000 re f", ".8 .6 -.6 .8 0 0"), (102,) * 3
    # Cells of less than two pixels are a tint: a line in one is as fine as it is.
    yield pattern("1 1", (1, 1), ".04 w .09 0 m .09 1 l S"), (245,) * 3
    yield pattern("1 1", (1, 1), ".4 w .3 0 m .3 1 l S"), (153,) * 3
    yield pattern("1 1", (-2, 2), "1 0 0 rg 0 0 1 1 re f", "0 -.25 .25 0 0 0"), (255, 191, 191)
    yield pattern("1 1", (1, 1), "0 0 1 rg 0 0 .8 1 re .2 0 .8 1 re f*"), (153, 153, 255)
    yield pattern("1 1", (1, 1), "0 0 1 rg 0 0 .8 1 re .2 0 .8 1 re f"), (0, 0, 255)
    yield pattern("1 1", (1, 1), "1 0 0 rg 0 0 1 1 re f 0 0 1 rg .6 0 .4 .5 re f"), (204, 0, 51)
    yield pattern(".0625 1000", (0.0625, 1000), ".0125 w .025 0 m .025 1000 l S"), (204,) * 3


def page(items):
    return document("/Pattern cs /P scn 0 0 1000 1000 re f", items, "/Pattern << /P 4 0 R >>", size=(1000, 1000))


def polygon_area(poly, x, y, crop=(0, 0, 24, 24)):
    """Clip a convex polygon to the crop and a unit pixel."""
    for axis, border, s in (
        (0, max(crop[0], x), 1),
        (0, min(crop[2], x + 1), -1),
        (1, max(crop[1], y), 1),
        (1, min(crop[3], y + 1), -1),
    ):
        if not poly:
            return 0
        out, prev = [], poly[-1]
        for p in poly:
            a = s * (p[axis] - border)
            b = s * (prev[axis] - border)
            if (a >= 0) != (b >= 0):
                t = b / (b - a)
                out.append(tuple(u + t * (v - u) for u, v in zip(prev, p)))
            if a >= 0:
                out.append(p)
            prev = p
        poly = out
    return 0.5 * abs(sum(i[0] * j[1] - j[0] * i[1] for i, j in zip(poly, poly[1:] + poly[:1])))


def transformed(work, binary):
    from math import floor, ceil

    peak = 0
    for a, b, c, d in (
        (0.8, 0.6, -0.6, 0.8),
        (0.61, 0, 0, 0.98),
        (1.4, -0.23, -0.8, -1.7),
        (-0.6, 0.7, 0.9, 1.3),
        (0, 1.1, -0.8, 0),
        (0.1, 0, 0, 0.32),
    ):
        e, f = 0.968, -0.73
        tile = pattern("3.25 2.75", (3.75, 3.125), ".3 .13 m 3.2 1.7 l .85 2.7 l h f", f"{a} {b} {c} {d} {e} {f}")
        data = document("/Pattern cs /P scn .23 .68 22.7 22.61 re f", [tile], "/Pattern << /P 4 0 R >>", size=(24, 24))
        out = render(work, binary, data, 24)
        assert out
        det = a * d - b * c
        corners = [(x - e, y - f) for x in (0, 24) for y in (0, 24)]

        def indices(coords):
            return range(floor(min(coords)), ceil(max(coords)))

        u = indices([(x * d - c * y) / det / 3.75 for x, y in corners])
        v = indices([(a * y - x * b) / det / 3.125 for x, y in corners])
        ref = [0.0] * 576
        for i in u:
            for j in v:
                poly = []
                for x, y in ((0.3, 0.13), (3.2, 1.7), (0.85, 2.7)):
                    x += i * 3.75
                    y += j * 3.125
                    poly.append((a * x + c * y + e, b * x + d * y + f))
                for x in indices([p[0] for p in poly]):
                    for y in indices([p[1] for p in poly]):
                        if 0 <= x < 24 and 0 <= y < 24:
                            ref[24 * (23 - y) + x] += polygon_area(poly, x, y, (0.23, 0.68, 22.93, 23.29))
        worst = max(abs(round(255 * (1 - v)) - r) for v, r in zip(ref, out[2][::3]))
        peak = max(peak, worst)
        assert worst <= 1, (a, b, c, d, worst)
    print("3,456 analytic triangle pixels under six placements, max error", peak)


def outlines(work, binary):
    # A full periodic background clipped to an oblique polygon. Exercise
    # both the general footprint integral and the indexed axial prefix
    # with a cell whose individual slats just touch.
    rows = " ".join(f"{i / 64} 0 .015625 1 re" for i in range(64)) + " f"
    polys = ([(3, 2), (22, 7), (9, 20)], [(12, 1), (23, 12), (12, 23), (1, 12)], [(1, 4), (20, 2), (22, 19), (4, 21)])
    for index, poly in enumerate(polys):
        path = " ".join(f"{x} {y} {'m' if not i else 'l'}" for i, (x, y) in enumerate(poly))
        cell = pattern(
            "1 1",
            (1, 1),
            rows if index == 2 else "0 0 1 1 re f",
            ("2 .4 .3 2 0 0", "-.75 .25 .25 .75 1 1", "2 0 0 3 0 0")[index],
        )
        pdf = document("/Pattern cs /P scn " + path + " h f", [cell], "/Pattern << /P 4 0 R >>", size=(24, 24))
        w, h, data = render(work, binary, pdf, 24)
        for y in range(h):
            for x in range(w):
                expected = round(255 * (1 - polygon_area(poly, x, y)))
                assert abs(data[3 * ((h - y - 1) * w + x)] - expected) <= 1, (index, x, y, expected)
    print("Three oblique pattern boundaries agree with analytic coverage")

    # When the lattice collapses in the u-v direction, a unit triangle
    # u+v<=1 projects to a linear ramp along the surviving u+v phase.
    # This tests the shape of the filtered result as well as its mean.
    for j, matrix in enumerate(("8 8 8 8.00000001 0 0", "7 8 7.00000001 8 0 0", "-8 2 -8 2.00000001 0 0")):
        tile = pattern("1 1", (1, 1), "0 0 m 1 0 l 0 1 l h f", matrix)
        pdf = document("/Pattern cs /P scn 0 0 24 24 re f", [tile], "/Pattern << /P 4 0 R >>", size=(24, 24))
        w, h, data = render(work, binary, pdf, 24)
        for y in range(h):
            for x in range(w):
                phase = ((x, y, -1 - x)[j] % 8 + 0.5) / 8
                assert abs(data[3 * ((h - y - 1) * w + x)] - round(255 * (1 - phase))) <= 1, (j, x, y, phase)
    print("Three thin lattice projections agree with the exact linear profile")


def long_outlines(work, binary):
    # Subdividing straight sides must preserve coverage, including holes.
    # Use the four original corners to compute the independent answer.
    outer = [(1.25, 4.5), (19.75, 1.25), (22.5, 20.75), (3.25, 22.25)]
    inner = [(6.25, 8), (15, 6.25), (17.25, 15.75), (8, 17.25)]

    def contour(poly, pieces):
        steps = []
        for a, b in zip(poly, poly[1:] + poly[:1]):
            for i in range(pieces):
                x, y = (u + (v - u) * i / pieces for u, v in zip(a, b))
                steps.append(f"{x} {y} {'l' if steps else 'm'}")
        return " ".join(steps) + " h "

    solid = pattern("1 1", (1, 1), "0 0 1 1 re f", ".16 .12 -.12 .16 .3 .7")
    for hole, op, subtract in ((inner, "f*", True), (inner[::-1], "f", True), (inner, "f", False)):
        path = contour(outer, 2048) + contour(hole, 1) + op
        pdf = document("/Pattern cs /P scn " + path, [solid], "/Pattern << /P 4 0 R >>", size=(24, 24))
        w, h, data = render(work, binary, pdf, 24)
        for y in range(h):
            for x in range(w):
                ink = polygon_area(outer, x, y) - subtract * polygon_area(inner, x, y)
                assert abs(data[3 * ((h - y - 1) * w + x)] - round(255 * (1 - ink))) <= 1, (op, x, y)

    # Each device axis covers an integer number of slat periods. Reuse
    # the integrated ink only, as the underlying color changes halfway.
    slats = pattern("1 1", (1, 1), "0 0 .25 1 re f", ".16 .12 -.12 .16 .3 .7")
    path = "1 0 0 rg 0 0 12 24 re f /Pattern cs /P scn " + contour(outer, 1) + " f"
    pdf = document(path, [slats], "/Pattern << /P 4 0 R >>", size=(24, 24))
    w, h, data = render(work, binary, pdf, 24)
    for y in range(7, 18):
        for x in range(5, 20):
            offset = 3 * ((h - y - 1) * w + x)
            assert tuple(data[offset : offset + 3]) == ((191, 0, 0) if x < 12 else (191,) * 3)
    print("Long contours, both winding rules and repeated ink on two backdrops passed")


def crosshatches(work, binary):
    # A pixel is inside one integral cell. Intersect the actual outline
    # polygon with each diagonal band. Union by inclusion-exclusion.
    def band(poly, slope, offset, radius):
        for side in (-1, 1):
            out = []
            if not poly:
                return []
            a = poly[-1]
            for b in poly:
                v = radius + side * (a[1] - slope * a[0] - offset)
                w = radius + side * (b[1] - slope * b[0] - offset)
                if (v >= 0) != (w >= 0):
                    out.append(tuple(i + (j - i) * v / (v - w) for i, j in zip(a, b)))
                if w >= 0:
                    out.append(b)
                a = b
            poly = out
        return poly

    peak = 0
    for n, width, poly in (
        (5, 0.25, [(1, 2), (22, 7), (8, 21)]),
        (8, 0.4, [(12, 1), (23, 12), (12, 23), (1, 12)]),
        (11, 0.73, [(2, 5), (21, 1), (20, 21), (7, 22)]),
    ):
        path = " ".join(f"{x} {y} {'m' if not i else 'l'}" for i, (x, y) in enumerate(poly))
        cell = pattern(f"{n} {n}", (n, n), f"{width} w 0 0 m {n} {n} l 0 {n} m {n} 0 l S")
        pdf = document("/Pattern cs /P scn " + path + " h f", [cell], "/Pattern << /P 4 0 R >>", size=(24, 24))
        w, h, data = render(work, binary, pdf, 24)
        for y in range(h):
            for x in range(w):
                u, v = x - x % n, y - y % n
                r = width / 2**0.5
                up, down = band(poly, 1, v - u, r), band(poly, -1, v + u + n, r)
                both = band(up, -1, v + u + n, r)
                area = polygon_area(up, x, y) + polygon_area(down, x, y) - polygon_area(both, x, y)
                error = abs(data[3 * ((h - y - 1) * w + x)] - round(255 * (1 - area)))
                assert error <= 1, (n, x, y, error)
                peak = max(peak, error)
    print("1,728 clipped crosshatch pixels, peak error", peak)


def nested_cases(side=144):
    """Pairs of equivalent nested and expanded cells at a fixed device scale."""
    page_box = f"0 0 {side} {side} re"
    paper = ".80 .87 .93 rg " + page_box + " f "
    fill = paper + "/Pattern cs /R scn " + page_box + " f"
    clip = (
        paper
        + f"4 3 {side - 11} {side - 8} re {side // 4} {side // 5} 36 42 re W* n "
        + "/Pattern cs /R scn "
        + page_box
        + " f"
    )
    stroke = paper + f"/Pattern CS /R SCN 11 w 9 10 {side - 21} {side - 21} re S"
    base = ".13 .17 .36 rg 0 0 1 1 re f "
    tint = ".85 .48 .08"
    stripe = ".125 0 .50 1 re f"
    turn = "15.5 4.5 -4.5 15.5 1.75 3.125"
    skew = "16.25 -2.25 4.5 14.75 7 11"
    upright = "16 0 0 16 0 0"
    inner = ".25 0 0 .25 0 0"

    def paint(content, items):
        return document(content, items, "/Pattern << /R 4 0 R >>", size=(side, side))

    def pair(code, matrix, step, kind, child, flat, extras=(), resources="", stencil=False):
        names = "/Pattern << /S 5 0 R >> "
        if stencil:
            names += "/ColorSpace << /U [/Pattern /DeviceRGB] >> "
        select = "/U cs " + tint if stencil else "/Pattern cs"
        root = pattern("1 1", step, base + select + " /S scn 0 0 1 1 re f", matrix, names, tiling=kind)
        # Keep the auxiliary resources at the same object numbers.
        expanded = pattern("1 1", step, base + flat, matrix, resources, tiling=kind)
        return paint(code, [root, child, *extras]), paint(code, [expanded, "null", *extras])

    def expand(mark):
        return " ".join(f"q .25 0 0 .25 {x / 4} {y / 4} cm {mark} Q" for y in range(4) for x in range(4))

    bars = " ".join(f"{i / 4 + 0.03125} 0 .125 1 re" for i in range(4)) + " f"
    coloured = tint + " rg " + stripe
    child = pattern("1 1", (1, 1), coloured, inner, tiling=3)
    yield "fraction", *pair(fill, turn, (1.125, -1.25), 1, child, tint + " rg " + bars)
    stencil = pattern("1 1", (1, 1), stripe, inner, paint=2)
    yield "stencil", *pair(clip, skew, (1, 1), 2, stencil, tint + " rg " + bars, stencil=True)
    near = "15.999999999999996 0 0 16 0 0"
    yield "rounding", *pair(fill, near, (1, 1), 3, child, tint + " rg " + bars)
    yield "pen", *pair(stroke, turn, (1, 1), 1, child, tint + " rg " + bars)
    alpha = "/ExtGState << /G << /ca .55 >> >>"
    fade = pattern("1 1", (1, 1), "/G gs " + coloured, inner, alpha)
    yield "overlap", *pair(fill, skew, (0.875, 0.9375), 3, fade, "/G gs " + tint + " rg " + bars, resources=alpha)

    picture = stream(
        bytes((204, 51, 102, 51, 204, 153)),
        "/Type /XObject /Subtype /Image /ColorSpace /DeviceRGB "
        "/Width 2 /Height 1 /BitsPerComponent 8 /Interpolate false",
    )
    image = pattern("1 1", (1, 1), "/I Do", inner, "/XObject << /I 6 0 R >>")
    colours = ".8 .2 .4 rg 0 0 .5 1 re f .2 .8 .6 rg .5 0 .5 1 re f"
    yield "image", *pair(fill, upright, (1, 1), 2, image, expand(colours), [picture])
    yield "turned_image", *pair(fill, turn, (1, 1), 2, image, expand(colours), [picture])

    faces = "/Font << /F 6 0 R >>"
    font = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    label = "1 .5 0 rg BT /F .86 Tf .18 .21 Td (H) Tj ET"
    letters = pattern("1 1", (1, 1), label, inner, faces)
    yield "letter", *pair(fill, turn, (1, 1), 2, letters, expand(label), [font], faces)

    shade = (
        "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 1 0] "
        "/Function << /FunctionType 2 /Domain [0 1] /C0 [1 .2 .6] /C1 [.2 1 .6] /N 1 >> "
        "/Extend [true true] >>"
    )
    shades = "/Shading << /L 6 0 R >>"
    grad = pattern("1 1", (1, 1), "/L sh", inner, shades)
    yield "gradient", *pair(fill, upright, (1, 1), 3, grad, expand("0 0 1 1 re W n /L sh"), [shade], shades)

    # The diamond contains the viewport, but the child has gaps.
    # Its backing colour must survive when the enclosing repeat is skipped.
    ground = ".2 .4 .8 rg "
    diamond = ".5 .125 m .875 .5 l .5 .875 l .125 .5 l h f"
    top = pattern(
        "1 1",
        (1, 1),
        ground + "0 0 1 1 re f /Pattern cs /S scn " + diamond,
        "4096 0 0 4096 -1792 -1792",
        "/Pattern << /S 5 0 R >>",
    )

    def gaps(matrix):
        return pattern("1 1", (1.25, 1.125), ".8 .2 .4 rg 0 0 1 1 re f", matrix)

    gap = gaps(".00390625 .0009765625 -.0009765625 .00390625 .4375 .4375")
    below = ground + page_box + " f /Pattern cs /R scn " + page_box + " f"
    yield "zoom_gap", paint(fill, [top, gap]), paint(below, [gaps("16 4 -4 16 0 0")])

    cells, bands = [], []
    for i in range(7):
        colour = ("1 0 .3" if i % 2 else "0 .6 .8") + " rg "
        x = 1 - 2 ** (-i)
        bands.append(f"{colour}{x} 0 {1 - x} 1 re f")
        nested = "/Pattern cs /S scn .5 0 .5 1 re f" if i < 6 else ""
        names = f"/Pattern << /S {5 + i} 0 R >>" if i < 6 else ""
        cells.append(
            pattern(
                "1 1",
                (1, 1),
                colour + "0 0 1 1 re f " + nested,
                ".5 0 0 .5 .5 0" if i else turn,
                names,
                tiling=i % 3 + 1,
            )
        )
    flat = pattern("1 1", (1, 1), " ".join(bands), turn)
    yield "seven", paint(fill, cells), paint(fill, [flat])


def nested_check(work, binary):
    for name, pdf, flat in nested_cases():
        a = render(work, binary, pdf, 144)
        b = render(work, binary, flat, 144)
        assert a and b and a[:2] == b[:2], name
        errors = [abs(x - y) for x, y in zip(a[2], b[2])]
        error = sum(errors) / len(errors)
        assert error < 0.75 and max(errors) <= 9, (name, error, max(errors))
        print(f"Nested {name} vs expanded paints, mean change {error:.3f}")


def stencil_colours(work, binary):
    """The same geometry in different inks must still paint in order."""
    cell = pattern("4 4", (3.25, 3.5), "0 0 m 3.9 .5 l 1.25 3.8 l h f", "1.1 .7 -.6 1.1 3 2", paint=2)
    resources = "/Pattern << /R 4 0 R >> /ColorSpace << /U [/Pattern /DeviceRGB] >>"
    marks = [
        f"/U cs {i % 2} {i % 3 / 3} {i % 5 / 5} /R scn {4.75 + 11 * i % 63} {5.25 + 23 * i % 67} 72.5 68.125 re f"
        for i in range(24)
    ]

    def draw(separator):
        pdf = document(separator.join(marks), [cell], resources, size=(144, 144))
        image = render(work, binary, pdf, 144)
        assert image
        return image[2]

    # The white mark leaves the paper unchanged and breaks the pattern run.
    a, b = draw(" "), draw(" 1 g 0 0 1 1 re f ")
    errors = [abs(x - y) for x, y in zip(a, b)]
    mean = sum(errors) / len(errors)
    assert mean < 0.15 and max(errors) <= 6, (mean, max(errors))
    print(f"Overlapping stencil colours vs separate marks, mean change {mean:.3f}")


def dense_check(work, binary):
    """Check that translated masks preserve the paper and the stroke union."""
    bars = pattern("2 2", (2, 2), "1 0 0 rg 0 0 1 2 re f")
    resources = "/Pattern << /R 4 0 R >> /Font << /F 5 0 R >>"
    font = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    paper = "0 0 1 rg 0 0 200 400 re f 0 1 0 rg 200 0 200 400 re f "
    fill = "/Pattern cs /R scn "
    pen = "/Pattern CS /R SCN .5 w "

    def draw(code):
        pdf = document(paper + code, [bars, font], resources, size=(400, 400))
        result = render(work, binary, pdf, 400)
        assert result and result[:2] == (400, 400)
        return result[2]

    grid = [(x, y) for y in range(0, 400, 4) for x in range(0, 400, 4)]
    boxes = draw(fill + " ".join(f"{x + 0.25} {y + 0.25} 2.5 2.5 re" for x, y in grid) + " f")
    strokes = draw(pen + " ".join(f"{x + 0.25} {y + 1.5} m {x + 2.75} {y + 1.5} l" for x, y in grid) + " S")

    def pixel(r, half):
        return bytes((r, 255 - r if half else 0, 0 if half else 255 - r))

    for data, rows in ((boxes, (0.75, 1, 0.75, 0)), (strokes, (0, 0.5, 0, 0))):
        for y in range(400):
            red = round(255 * 0.75 * rows[y % 4])
            for half in range(2):
                start = 3 * ((399 - y) * 400 + 200 * half)
                assert data[start : start + 600] == (pixel(red, half) + pixel(0, half)) * 100, (y, half)
    print("10,000 rectangles and strokes agree with analytic coverage on both backdrops")

    lines = " ".join("(" + (f"Overlapping Ovals 089 {i % 3} " * 4) + ") '" for i in range(20))

    def text(mode):
        return f"BT {mode} Tr /F 8 Tf 13 TL 4 389 Td {lines} ET"

    direct = draw(fill + text(0))
    clipped = draw(fill + text(7) + " 0 0 400 400 re f")
    # Letters are sampled more finely where they need not be a clip.
    assert max(abs(a - b) for a, b in zip(direct, clipped)) <= 8 and max(direct[::3]) > 0
    assert max(draw(pen + text(1))[::3]) > 0
    path = " ".join(f"{x} 3 m {x + 5} 15 l" for x in range(1, 394, 2))
    assert draw(pen + path + " S") == draw(pen + path + " " + path + " S")
    print("Text fill agrees with text as clip, overlapping strokes paint only once")


def occluded(work, binary):
    # Closed loops entirely inside, outside, or across a rectangle's side.
    # All endpoints are on pixel corners, so each output pixel has one ink.
    rect = "4 0 12 16 re f "
    loops = " ".join(f"{x} {y} 2 2 re" for y in range(1, 16, 3) for x in range(0, 14, 3))

    def render_cell(content):
        p = pattern("16 16", (16, 16), content, resources="/ExtGState << /G << /ca .5 >> >>")
        pdf = document("/Pattern cs /P scn 0 0 16 16 re f", [p], "/Pattern << /P 4 0 R >>", size=(16, 16))
        return render(work, binary, pdf, 16)[2]

    black, white, red = [0] * 3, [255] * 3, [255, 0, 0]
    for boundary, first, last, cover, front in (
        (4, rect, "", black, black),
        (4, "1 0 0 rg " + rect + "0 g ", "", red, black),
        (4, "", "1 0 0 rg " + rect, red, red),
        (8, "q 8 0 8 16 re W n " + rect + "Q ", "", black, black),
        (4, "", "/G gs 1 0 0 rg " + rect, [255, 128, 128], [128, 0, 0]),
    ):
        rgb = render_cell(first + loops + " f* " + last)
        for y in range(16):
            for x in range(16):
                mark = x < 14 and x % 3 != 2 and y % 3 != 0
                expected = (front if mark else cover) if x >= boundary else (black if mark else white)
                i = 3 * ((15 - y) * 16 + x)
                assert all(abs(a - b) <= 1 for a, b in zip(rgb[i : i + 3], expected)), (x, y, rgb[i : i + 3], expected)
    print("Covered contours, crossing loops, contrasting inks, clips and alpha passed")


def blended_patterns(work, binary):
    """Red and blue occupy a quarter-pixel each, with clear gaps.
    The page has opaque black, half-transparent green and clear strips."""
    stripes = pattern("1 1", (1, 1), "1 0 0 rg 0 0 .25 1 re f 0 0 1 rg .5 0 .25 1 re f")
    nested = pattern("4 4", (4, 4), "/Pattern cs /Inner scn 0 0 4 4 re f", resources="/Pattern << /Inner 5 0 R >>")
    ink = "0 g 0 0 6 12 re f /Half gs 0 1 0 rg 6 0 6 12 re f "
    for mode in ("Screen", "Multiply", "Exclusion", "Overlay"):
        spaces = f"/Pattern << /P 4 0 R >> /ExtGState << /Half << /ca .5 >> /Mix << /BM /{mode} /ca .5 /CA .5 >> >>"
        for cells in ([stripes], [nested, stripes]):
            for use in ("/Pattern cs /P scn 0 0 18 12 re f", "/Pattern CS /P SCN 12 w 0 6 m 18 6 l S"):
                page = document(ink + "/Mix gs " + use, cells, spaces, (18, 12))
                w, h, rgb = render(work, binary, page, 18)
                for x in range(w):
                    a = 1 if x < 6 else 0.5 if x < 12 else 0
                    g = 0.5 if 6 <= x < 12 else 0
                    white = 0.75 * (1 - a)
                    red = white + 0.125 * (1 - a if mode in ("Multiply", "Overlay") else 1)
                    green = white + g * (0.75 if mode == "Multiply" else 1)
                    expected = [round(255 * c) for c in (red, green, red)]
                    for y in range(h):
                        k = 3 * (y * w + x)
                        assert all(abs(q - s) <= 1 for q, s in zip(rgb[k : k + 3], expected)), (
                            mode,
                            x,
                            y,
                            rgb[k : k + 3],
                            expected,
                        )
    print("Flat and nested pattern fills and strokes on three backdrop opacities passed")


def band_integral(start, dx, dy, period, width):
    """Integral over a unit square of a periodic stripe, or a linear ramp."""

    def primitive(u, order):
        n, t = divmod(u, period)
        if width:
            if order == 1:
                return n * width + min(t, width)
            return n * width * ((n + 1) * period / 2 - width / 2 + t) + (t * t - max(0, t - width) ** 2) / 2
        if order == 1:
            return (n * period + t * t / period) / 2
        return n * period * ((n - 1) * period / 4 + period / 6 + t / 2) + t**3 / (6 * period)

    if not dx or not dy:
        step = dx or dy
        return (primitive(start + step, 1) - primitive(start, 1)) / step
    return (
        primitive(start + dx + dy, 2) + primitive(start, 2) - primitive(start + dx, 2) - primitive(start + dy, 2)
    ) / (dx * dy)


def doubled(work, binary):
    """A pattern painted twice with half of its ink covers like one painted once with three quarters.
    Forty patterns that each paint the next one twice do not take 2^40 steps."""
    size = (120, 120)
    inks = "/ExtGState << /Half << /ca .5 >> /Most << /ca .75 >> >>"
    whole = "0 0 120 120 re f"

    def tile(code, scale, child=""):
        return pattern("10 10", (10, 10), code, f"{scale} 0 0 {scale} 1 2", f"{inks} {child}")

    child = "/Pattern << /P 5 0 R >>"
    for scale in (0.3, 0.9, 2.3, 6):
        leaf = tile("1 0 0 rg 0 0 5 6 re f 0 0 1 rg 5 5 4 5 re f", 0.41 * scale)
        pages = []
        for code in ("/Half gs 0 0 9 8 re f 0 0 9 8 re f", "/Most gs 0 0 9 8 re f"):
            outer = tile("/Pattern cs /P scn " + code, scale, child)
            pages.append(document("/Pattern cs /P scn " + whole, (outer, leaf), "/Pattern << /P 4 0 R >>", size))
        twice, once = (render(work, binary, pdf, 331) for pdf in pages)
        far = [abs(a - b) for a, b in zip(twice[2], once[2])]
        assert max(far) <= 8 and sum(far) < len(far) / 2, scale
    cells, share = [], 1
    for k in range(39):
        cells.append(tile("/Pattern cs /P scn /Half gs " + "0 0 10 10 re f " * 2, 1, f"/Pattern << /P {5 + k} 0 R >>"))
        share = 1 - (1 - share / 2) ** 2
    cells.append(tile("1 0 0 rg 0 0 10 10 re f", 1))
    pdf = document("/Pattern cs /P scn " + whole, cells, "/Pattern << /P 4 0 R >>", size)
    light = render(work, binary, pdf, 31)[2]
    assert min(light[::3]) == 255 and max(abs(v - 255 * (1 - share)) for v in light[1::3] + light[2::3]) < 2, share


def hatch_map(work, binary):
    """5,000 disjoint areas, alternating inks, phases, fills and strokes."""
    bases = [(1, 0, 0, 1), (0.8, 0.6, -0.6, 0.8), (0.6, -0.8, 0.8, 0.6), (-1, 0.35, 0.4, 0.7)]
    cells, names, draws, expected = [], [], [], []
    for k in range(12):
        basis = " ".join(map(str, bases[k % 4]))
        width, step = 0.6 + 0.2 * (k // 4), 3.25 + 0.125 * k
        cells.append(pattern(f"{step} 6", (step, 6), f"0 0 {width} 6 re f", f"{basis} .2 .5", paint=2))
        names.append(f"/P{k} {4 + k} 0 R")
    for i in range(5000):
        k, x, y = i % 12, 10 * (i % 100), 10 * (i // 100)
        ink = [(i * c % 997) / 1000 for c in (23, 59, 53)]
        color = " ".join(map(str, ink)) + f" /P{k}"
        if i // 12 % 2:
            draws.append(f"/U CS {color} SCN 4 w {x + 1} {y + 5} m {x + 9} {y + 5} l S")
        else:
            draws.append(
                f"/U cs {color} scn {x + 1} {y + 1} m {x + 9} {y + 2} l {x + 8} {y + 9} l {x + 2} {y + 8} l h f"
            )
        a, b, c, d = bases[k % 4]
        h, v = d / (a * d - b * c), -c / (a * d - b * c)
        u = h * (x + 4 - 0.2) + v * (y + 4 - 0.5)
        alpha = band_integral(u, h, v, 3.25 + 0.125 * k, 0.6 + 0.2 * (k // 4))
        expected.append([round(255 * (1 - alpha + alpha * t)) for t in ink])
    resources = "/Pattern << " + " ".join(names) + " >> /ColorSpace << /U [/Pattern /DeviceRGB] >>"
    pdf = document("\n".join(draws), cells, resources, (1000, 500))
    w, h, rgb = render(work, binary, pdf, 1000)
    for i, ink in enumerate(expected):
        offset = 3 * ((h - 5 - 10 * (i // 100)) * w + 10 * (i % 100) + 4)
        assert max(abs(t - s) for t, s in zip(rgb[offset : offset + 3], ink)) <= 1, (i, ink, rgb[offset : offset + 3])
    print("Alternating pattern fills and strokes with 5,000 inherited inks passed")


def picture_cells(work, binary, vertical=False):
    """Image and gradient phases on changing paper, including cut pixels."""
    transform = "-.6 .8 .8 .6 .25 .5" if vertical else ".8 .6 -.6 .8 .25 .5"
    size = "/Width 1 /Height 2" if vertical else "/Width 2 /Height 1"
    end = "0 1" if vertical else "1 0"
    left, right = bytes([0, 44, 100]), bytes([217, 243, 235])
    # Image rows run from top to bottom. Transposing the lattice
    # exchanges its axes but leaves the projected signal unchanged.
    cells = [
        pattern(
            "8 8",
            (8, 8),
            "/A gs 8 0 0 8 0 0 cm /I Do",
            transform,
            "/XObject << /I 6 0 R >> /ExtGState << /A << /ca .6 >> >>",
        ),
        pattern("8 8", (8, 8), "8 0 0 8 0 0 cm /S sh", transform, "/Shading << /S 7 0 R >>"),
        stream(
            right + left if vertical else left + right,
            f"/Type /XObject /Subtype /Image {size} /BitsPerComponent 8 /ColorSpace /DeviceRGB",
        ),
        f"<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 {end}] "
        "/Function << /FunctionType 2 /Domain [0 1] /C0 [1 .2 .6] /C1 [.2 1 .6] /N 1 >> "
        "/Extend [true true] >>",
    ]
    # First request whole-pixel masks, then reuse the same programs
    # for narrow fractional marks long enough to filter the sides.
    # The opaque reset must leave no trace of the earlier backdrop.
    draws = [f"/Pattern cs /P{i} scn 0 0 m 144 0 l 72 144 l h f" for i in range(2)]
    draws.extend(f"/Pattern cs /P{i % 2} scn {i + 0.25} .5 2.5 139.25 re f" for i in range(80))
    draws.extend(["1 g 0 0 144 144 re f", "0 g 0 0 144 72 re f"])
    for i in range(4):
        x, y = i % 2 * 72, i // 2 * 72
        draws.append(f"/Pattern cs /P{i % 2} scn {x + 0.25} {y + 0.5} 70.5 69.25 re f")
    pdf = document("\n".join(draws), cells, "/Pattern << /P0 4 0 R /P1 5 0 R >>", (144, 144))
    w, h, rgb = render(work, binary, pdf, 144)
    errors = []
    for y in range(h):
        paper = 255 if y >= 72 else 0
        for x in range(w):
            image = x < 72
            l, r = max(x, x // 72 * 72 + 0.25), min(x + 1, x // 72 * 72 + 70.75)
            b, t = max(y, y // 72 * 72 + 0.5), min(y + 1, y // 72 * 72 + 69.75)
            if l >= r or b >= t:
                expected = [paper] * 3
            else:
                start = 0.8 * (l - 0.25) + 0.6 * (b - 0.5)
                f = band_integral(start, 0.8 * (r - l), 0.6 * (t - b), 8, 4 if image else None)
                lo, hi = ([217, 243, 235], [0, 44, 100]) if image else ([255, 51, 153], [51, 255, 153])
                a = (r - l) * (t - b) * (0.6 if image else 1)
                expected = [round(paper + a * (u + f * (v - u) - paper)) for u, v in zip(lo, hi)]
            k = 3 * ((h - y - 1) * w + x)
            errors.extend(abs(c - d) for c, d in zip(rgb[k : k + 3], expected))
    mean = sum(errors) / len(errors)
    assert mean < 0.5 and max(errors) <= 4, (mean, max(errors))
    print(f"Image and gradient cell integrals, mean error {mean:.3f}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        hatch_map(Path(work), sys.argv[1])
        picture_cells(Path(work), sys.argv[1])
        picture_cells(Path(work), sys.argv[1], vertical=True)
        blended_patterns(Path(work), sys.argv[1])
        nested_check(Path(work), sys.argv[1])
        doubled(Path(work), sys.argv[1])
        stencil_colours(Path(work), sys.argv[1])
        dense_check(Path(work), sys.argv[1])
        occluded(Path(work), sys.argv[1])
        transformed(Path(work), sys.argv[1])
        outlines(Path(work), sys.argv[1])
        long_outlines(Path(work), sys.argv[1])
        crosshatches(Path(work), sys.argv[1])
        for i, (p, c) in enumerate(fixtures()):
            start = time.monotonic()
            out = render(Path(work), sys.argv[1], page([p]), 1000)
            assert out, i
            levels = [set(out[2][k::3]) for k in range(3)]
            assert all(max(abs(x - c[j]) for x in s) <= 1 for j, s in enumerate(levels)), (i, levels)
            print(i, round(time.monotonic() - start, 3), levels)
        red = pattern("4 4", (4, 4), "1 0 0 rg 0 0 2 4 re f 0 0 1 rg 2 0 2 4 re f")
        for size in (0.027, 0.33, 1.25):
            mask = pattern(
                "1 1",
                (1, 1),
                "/Pattern cs /Inner scn 0 0 1 1 re f",
                f"{size} 0 0 {size} 0 0",
                "/Pattern << /Inner 5 0 R >>",
            )
            out = render(Path(work), sys.argv[1], page([mask, red]), 128)
            assert out and out[2] == bytes([255, 0, 0]) * 128**2
        triangle = pattern("1 1", (1, 1), "0 0 m 1 0 l 0 1 l h f", ".01 0 0 .01 0 0")
        out = render(Path(work), sys.argv[1], page([triangle]), 128)
        assert out and min(out[2]) >= 127 and max(out[2]) <= 128
        print("Visible fraction of nested paints and transparent period passed")
        hatch = pattern("8 8", (8, 8), ".4 w 0 0 m 8 8 l 0 8 m 8 0 l S")
        t = time.monotonic()
        out = render(Path(work), sys.argv[1], page([hatch]), 1000)
        assert out and out[2][:24] * 125 == out[2][:3000]
        assert out[2][:24000] * 125 == out[2]
        print("Transparent diagonal hatch repeats in both axes", time.monotonic() - t)
