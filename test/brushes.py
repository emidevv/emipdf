#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Independent fill and stroke pattern tests. Run with fallback disabled."""

from math import cos, hypot, pi, sin, sqrt
from pdfwriter import document, render, stream
import random
import sys
import tempfile


PAPER = "0 .25 .5 rg 0 0 48 48 re f "
PICK = "/Pattern CS /P SCN "
RES = "/Pattern << /P 4 0 R >> "
RING = "6 w 8 8 32 32 re S"
BACK = (0, 64, 128)
RED = (255, 0, 0)


def tile(code, stencil=False, offset=0):
    return stream(
        code,
        f"/Type /Pattern /PatternType 1 /PaintType {2 if stencil else 1}"
        " /TilingType 1 /XStep 4 /YStep 4 /BBox [0 0 4 4] /Resources << >>"
        f" /Matrix [1 0 0 1 {offset} 0]",
    )


def shading(kind, extra=""):
    pattern = "<< /Type /Pattern /PatternType 2 /Shading 5 0 R >>"
    spec = f"/ShadingType {kind} /ColorSpace /DeviceRGB "
    if kind == 1:
        fn = stream("{48 div exch 48 div exch .25}", "/FunctionType 4 /Domain [0 48 0 48] /Range [0 1 0 1 0 1]")
        return [pattern, "<< " + spec + "/Domain [0 48 0 48] /Function 6 0 R >>", fn]
    if kind in (2, 3):
        coords = "[8 0 40 0]" if kind == 2 else "[24 24 0 24 24 24] /Extend [true true]"
        fn = "<< /FunctionType 2 /Domain [0 1] /C0 [0 0 1] /C1 [1 0 0] /N 1 >>"
        return [pattern, f"<< {spec}/Coords {coords} /Function {fn} {extra} >>"]
    spec += "/BitsPerFlag 8" if kind == 4 else "/VerticesPerRow 2"
    spec += " /Decode [0 48 0 48 0 1 0 1 0 1] /BitsPerCoordinate 8 /BitsPerComponent 8"
    mesh = b"".join(
        (bytes([int(i == 3)]) if kind == 4 else b"") + bytes([x, y, 51, 153, 204])
        for i, (x, y) in enumerate(((0, 0), (255, 0), (0, 255), (255, 255)))
    )
    return [pattern, stream(mesh, spec)]


def check(work, binary):
    def draw(code, objects, resources=RES):
        pdf = document(PAPER + code, objects, resources, size=(48, 48))
        result = render(work, binary, pdf, 48)
        assert result, code
        return result[2]

    def pixels(data, expected, tolerance=1):
        for y in range(48):
            for x in range(48):
                i = 3 * ((47 - y) * 48 + x)
                rgb = data[i : i + 3]
                answer = expected(x, y)
                assert max(abs(u - v) for u, v in zip(rgb, answer)) <= tolerance, (x, y, tuple(rgb), answer)

    # A path transform changes the pen. Pattern phase follows the form
    # or page's default user space, including when there is a second cm.
    striped = tile("1 0 0 rg 0 0 2 4 re f", offset=1)
    straight = "2 0 0 1 0 0 cm 8 w 3 24 m 21 24 l S"
    pixels(
        draw(PICK + straight, [striped]), lambda x, y: RED if 6 <= x < 42 and 20 <= y < 28 and (x - 1) % 4 < 2 else BACK
    )

    # Integrate the exact circular cap profile in thin vertical slices.
    # Each pixel lies wholly in one colored stripe or a gap.
    bands_tile = tile("1 0 0 rg 0 0 2 4 re f 0 0 1 rg 2 0 1 4 re f")

    def height(u):
        distance = max(0, 10.37 - u, u - 38.03)
        return sqrt(max(0, 3.75**2 - distance**2))

    heights = [[height(x + (i + 0.5) / 256) for i in range(256)] for x in range(48)]

    def caps(x, y):
        ink = (RED, RED, (0, 0, 255), BACK)[x % 4]
        a = sum(max(0, min(y + 1, 20.7 + h) - max(y, 20.7 - h)) for h in heights[x]) / 256
        return tuple(round(b + a * (c - b)) for b, c in zip(BACK, ink))

    pixels(draw(PICK + "1 J 7.5 w 10.37 20.7 m 38.03 20.7 l S", [bands_tile]), caps, 3)

    form = stream(
        PICK + "4 w 2 11 m 20 11 l S", "/Type /XObject /Subtype /Form /BBox [0 0 22 22] /Resources << " + RES + ">>"
    )
    pixels(
        draw("2 0 0 2 1 3 cm /F Do", [striped, form], "/XObject << /F 5 0 R >>"),
        lambda x, y: RED if 5 <= x < 41 and 21 <= y < 29 and (x - 3) % 8 < 4 else BACK,
    )

    stencil = tile("0 0 4 4 re f", True)
    spaces = RES + "/ColorSpace << /C [/Pattern /DeviceRGB] /G [/Pattern /DeviceGray] >>"
    data = draw(
        "8 w /C CS .2 .6 .8 /P SCN 4 10 m 44 10 l S /G CS .25 /P SCN 4 20 m 44 20 l S 1 0 0 RG 4 30 m 44 30 l S",
        [stencil],
        spaces,
    )

    def bands(x, y):
        if 4 <= x < 44:
            for j, c in enumerate(((51, 153, 204), (64,) * 3, RED)):
                if 6 <= y - 10 * j < 14:
                    return c
        return BACK

    pixels(data, bands)

    # The fill keeps its own color in a combined operator.
    ink = tile("1 0 0 rg 0 0 4 4 re f")
    pixels(
        draw("0 1 0 rg " + PICK + "6 w 8 8 32 32 re B", [ink]),
        lambda x, y: (0, 255, 0) if 11 <= x < 37 and 11 <= y < 37 else RED if 5 <= x < 43 and 5 <= y < 43 else BACK,
    )

    # A shifted gradient samples default space even after path scaling.
    ramp = shading(2)
    ramp[0] = ramp[0].replace("/Shading", "/Matrix [.5 0 0 1 6 0] /Shading")

    def shifted(x, y):
        if not (10 <= x < 26 and 20 <= y < 28):
            return BACK
        r = (x + 0.5 - 10) / 16
        return (round(255 * r), 0, round(255 * (1 - r)))

    pixels(draw(PICK + straight, ramp), shifted)

    # Mitered stroke with a hole. Inspect every pixel both inside and
    # outside the stroke, including unextended ends and background.
    for kind, bg in ((1, ""), (2, ""), (2, "/Background [0 1 0]"), (3, ""), (4, ""), (5, "")):

        def expected(x, y):
            if not (5 <= x < 43 and 5 <= y < 43) or (11 <= x < 37 and 11 <= y < 37):
                return BACK
            if kind == 1:
                return (round((x + 0.5) * 255 / 48), round((y + 0.5) * 255 / 48), 64)
            if kind >= 4:
                return (51, 153, 204)
            if kind == 2 and not 8 <= x < 40:
                return (0, 255, 0) if bg else BACK
            t = (x + 0.5 - 8) / 32 if kind == 2 else min(1, hypot(x - 23.5, y - 23.5) / 24)
            return (round(255 * t), 0, round(255 * (1 - t)))

        pixels(draw(PICK + RING, shading(kind, bg)), expected)
        # A transformed even-odd fill has exactly the same footprint.
        # Both dimensions of the hole depend on the path CTM, but the
        # resource matrix must still start at the page's default origin.
        shell = "/Pattern cs /P scn 2 0 0 2 0 0 cm 2.5 2.5 19 19 re 5.5 5.5 13 13 re f*"
        pixels(draw(shell, shading(kind, bg)), expected)

    path = "3.25 1 39 40 re W n 3.5 w [5 3] 1 d 2 J 2 j 2 7 m 31 40 l 43 23 l S"
    solid = draw("1 0 0 RG " + path, [], "")
    patterned = draw(PICK + path, [tile("1 0 0 rg 0 0 4 4 re f")])
    assert max(abs(x - y) for x, y in zip(solid, patterned)) <= 1
    # CA scales the final contribution once, including at a crossing.
    ink = RES + "/ExtGState << /G << /CA .375 >> >>"
    cross = PICK + "7 w 3 6 m 44 38 l 3 38 m 44 6 l S"
    for objects in ([striped], shading(1), shading(2), shading(3), shading(4), shading(5)):
        opaque = draw(cross, objects, ink)
        actual = draw("/G gs " + cross, objects, ink)
        expected = [round(0.625 * BACK[i % 3] + 0.375 * c) for i, c in enumerate(opaque)]
        assert max(abs(x - y) for x, y in zip(actual, expected)) <= 1
    # Crop the local target, then shear the path into the clip. Verify
    # coverage against a solid fill and opacity against the opaque result.
    prefix = "5 4 38 39 re W n 1 .25 .5 1 -2 1 cm "
    shape = "4 6 m 33 8 l 23 43 l 3 19 l h f"
    solid = draw(prefix + "1 0 0 rg " + shape, [], "")
    pick = "/Pattern cs /P scn "
    red = tile("1 0 0 rg 0 0 4 4 re f")
    ink = RES + "/ExtGState << /G << /ca .375 >> >>"
    for objects in ([red], shading(2), shading(3), shading(4), shading(5)):
        opaque = draw(pick + prefix + shape, objects, ink)
        actual = draw("/G gs " + pick + prefix + shape, objects, ink)
        expected = [round(0.625 * BACK[i % 3] + 0.375 * c) for i, c in enumerate(opaque)]
        assert max(abs(x - y) for x, y in zip(actual, expected)) <= 2
        if objects == [red]:
            assert max(abs(x - y) for x, y in zip(solid, opaque)) <= 2
    turns(work, binary)
    print("Colored, stencil, dashed and shaded strokes, turns, six even-odd rings and five cropped fills passed")


def turns(work, binary):
    """Pointed joins where curves with short handles turn back are the same through an opacity."""
    r = random.Random(3)
    marks = []
    for cell in range(36):
        x, y, way = 40 * (cell % 6) + r.uniform(12, 28), 40 * (cell // 6) + r.uniform(12, 28), r.uniform(0, 2 * pi)
        path = f"{r.choice([1, 2, 5])} w {r.choice([6, 15])} M {x:.3f} {y:.3f} m "
        for _ in range(3):
            near, far, size = r.choice([0, 0.3, 5]), r.choice([0, 0.3, 5]), r.uniform(4, 12)
            last = way + r.uniform(-0.8, 0.8)
            end = x + size * cos(way), y + size * sin(way)
            path += f"{x + near * cos(way):.3f} {y + near * sin(way):.3f} "
            path += f"{end[0] - far * cos(last):.3f} {end[1] - far * sin(last):.3f} {end[0]:.3f} {end[1]:.3f} c "
            (x, y), way = end, last + pi + r.choice([-0.3, -0.1, 0.1, 0.3])
        marks.append(path + "S\n")
    code = "".join(marks)
    form = stream(code, "/Type /XObject /Subtype /Form /BBox [0 0 240 240]")
    states = "/ExtGState << /G << /CA .5 >> >> /XObject << /F 4 0 R >>"
    ways = code, "/G gs " + code, "/G gs /F Do"
    opaque, state, inside = (render(work, binary, document(v, [form], states, size=(240, 240)), 480)[2] for v in ways)
    # Marks that lie over each other are darker than half.
    alone = [i for i, (a, b) in enumerate(zip(opaque, state)) if b >= 127]
    assert len(alone) > 0.9 * len(opaque)
    assert max(abs(255 - (255 - opaque[i]) / 2 - state[i]) for i in alone) <= 1
    assert max(abs(a - b) for a, b in zip(state, inside)) <= 1


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        check(work, sys.argv[1])
